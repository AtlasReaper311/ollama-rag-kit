"""FastAPI service wiring retrieval, generation, and memory together.

Startup order matters: wait for Ollama, connect to private Qdrant for memory,
then verify dependencies. The checks retry rather than relying on
compose healthchecks, because the application owning its own readiness
works identically in compose, plain docker run, and any future
orchestrator.
"""

import asyncio
import logging
from pathlib import Path
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.failure_capture import (
    FailureCaptureError,
    FailureCaptureRequest,
    write_failure_capture,
)
from app.notify import send_alert
from app.retriever import (
    CorpusUnreachable,
    generate_answer,
    public_boundary_refusal,
    public_source_event,
    retrieve,
)
from app.auth import AtlasSecretMiddleware, load_required_secret
from app.streaming import router as streaming_router
from app.vector_store import connect_collection
from app.write_policy import require_writes_enabled, write_freeze_enabled

logger = logging.getLogger(__name__)

READINESS_ATTEMPTS = 30
READINESS_DELAY_SECONDS = 2.0


# --------------------------------------------------------------------- #
# Request / response models                                              #
# --------------------------------------------------------------------- #


class AskRequest(BaseModel):
    """A question against the indexed documents."""

    question: str = Field(min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class SourceOut(BaseModel):
    """Provenance for one context block used in the answer."""

    source: str
    chunk_index: int
    score: float
    preview: str
    id: str = ""
    title: str = ""
    url: str = ""
    doc_type: str = ""
    heading: str = ""
    source_class: str = ""
    source_scope: str = ""
    source_lifecycle: str = ""


class AskResponse(BaseModel):
    """Grounded answer plus the evidence it was built from."""

    answer: str
    sources: list[SourceOut]
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: int


class FailureCaptureResponse(BaseModel):
    """Draft eval capture result returned to the Worker."""

    stored: bool
    case_id: str
    filename: str


# --------------------------------------------------------------------- #
# Startup helpers                                                        #
# --------------------------------------------------------------------- #


async def _wait_for_ollama(client: httpx.AsyncClient, settings: Settings) -> None:
    """Block until Ollama answers /api/tags, or raise after the retry budget.

    Containers race their dependencies on boot; retrying here means
    `docker compose up` succeeds regardless of whether Ollama or this
    service wins the race.
    """
    for attempt in range(1, READINESS_ATTEMPTS + 1):
        try:
            response = await client.get(
                f"{settings.ollama_host}/api/tags", timeout=settings.health_timeout_seconds
            )
            response.raise_for_status()
            logger.info("Ollama reachable at %s", settings.ollama_host)
            return
        except Exception:  # noqa: BLE001 - any failure means "not ready yet"
            logger.info(
                "Waiting for Ollama at %s (attempt %d/%d)",
                settings.ollama_host,
                attempt,
                READINESS_ATTEMPTS,
            )
            await asyncio.sleep(READINESS_DELAY_SECONDS)
    raise RuntimeError(
        f"Ollama unreachable at {settings.ollama_host}. On Windows, check that "
        "OLLAMA_HOST=0.0.0.0 is set on the host (see README, Networking)."
    )


def _connect_vector_store(settings: Settings):
    """Connect to private Qdrant and return the collection.

    Cosine space is set at creation time: with normalised embeddings it
    makes distance interpretable (score = 1 - distance), and it cannot be
    changed after the collection exists.
    """
    last_error: Exception | None = None
    for attempt in range(1, READINESS_ATTEMPTS + 1):
        try:
            return connect_collection(settings)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            logger.info(
                "Waiting for private Qdrant at %s (attempt %d/%d)",
                settings.qdrant_url,
                attempt,
                READINESS_ATTEMPTS,
            )
            time.sleep(READINESS_DELAY_SECONDS)
    raise RuntimeError(f"Qdrant unreachable: {last_error}")


async def _check_model_presence(
    client: httpx.AsyncClient, settings: Settings
) -> dict[str, bool]:
    """Report whether the configured models exist in Ollama.

    Missing models are warned about rather than auto-pulled: a multi-GB
    download inside container startup hides cost and fails opaquely.
    Pulling stays an explicit, visible host-side step.
    """
    response = await client.get(
        f"{settings.ollama_host}/api/tags", timeout=settings.health_timeout_seconds
    )
    response.raise_for_status()
    available = {model["name"] for model in response.json().get("models", [])}

    def has(name: str) -> bool:
        return name in available or f"{name}:latest" in available

    provider = settings.llm_provider.strip().lower()
    check_llm_in_ollama = provider == "ollama"
    presence = {"embed_model": has(settings.embed_model)}
    if check_llm_in_ollama:
        presence["llm_model"] = has(settings.llm_model)
    else:
        presence["generation_provider"] = True
    for key, model in (("embed_model", settings.embed_model), ("llm_model", settings.llm_model)):
        if key == "llm_model" and not check_llm_in_ollama:
            continue
        if not presence[key]:
            logger.warning("Model %s not found in Ollama. Run: ollama pull %s", model, model)
    return presence


# --------------------------------------------------------------------- #
# Application                                                            #
# --------------------------------------------------------------------- #


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    app.state.settings = settings
    app.state.write_frozen = write_freeze_enabled()
    app.state.http = httpx.AsyncClient()
    # Local ingest state removed: atlas-corpus owns document ingest.

    try:
        await _wait_for_ollama(app.state.http, settings)
        app.state.collection = _connect_vector_store(settings)
        await _check_model_presence(app.state.http, settings)

        if settings.notify_on_start:
            await send_alert(
                settings,
                title="ollama-rag-kit online",
                message="retrieval delegated to atlas-corpus; memory and generation stay local",
                level="success",
            )
    except Exception as exc:
        await send_alert(
            settings,
            title="ollama-rag-kit failed to start",
            message=str(exc),
            level="failure",
        )
        raise

    yield

    await app.state.http.aclose()


app = FastAPI(
    title="ollama-rag-kit",
    description="Ramone RAG over atlas-corpus: local embeddings, private Qdrant memory, and FastAPI.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(AtlasSecretMiddleware, secret=load_required_secret())
app.include_router(streaming_router)

@app.get("/", include_in_schema=False)
async def root() -> RedirectResponse:
    # FastAPI ships interactive docs for free; make them discoverable.
    return RedirectResponse(url="/docs")


@app.get("/health")
async def health():
    """Dependency-aware health: 200 when fully operational, 503 when degraded.

    Returning 503 on degradation lets compose healthchecks, Uptime Kuma,
    and load balancers all read the same signal without parsing the body.
    """
    settings: Settings = app.state.settings
    status: dict = {
        "service": "ollama-rag-kit",
        "status": "ok",
        "vector_backend": settings.vector_backend,
        "write_frozen": app.state.write_frozen,
    }
    degraded = False
    vector_store_ok = False

    try:
        models = await _check_model_presence(app.state.http, settings)
        status["ollama"] = {"reachable": True, **models}
        if not all(models.values()):
            degraded = True
    except Exception as exc:  # noqa: BLE001
        status["ollama"] = {"reachable": False, "error": str(exc)}
        degraded = True

    try:
        count = app.state.collection.count()
        status[settings.vector_backend] = {"reachable": True, "indexed_chunks": count}
        vector_store_ok = True
    except Exception as exc:  # noqa: BLE001
        status[settings.vector_backend] = {"reachable": False, "error": str(exc)}
        degraded = True

    status["vector_store_ok"] = vector_store_ok

    try:
        corpus = await app.state.http.get(
            f"{settings.atlas_corpus_url.rstrip('/')}/health",
            timeout=settings.health_timeout_seconds,
        )
        status["atlas_corpus"] = {"reachable": corpus.status_code == 200}
        if corpus.status_code != 200:
            degraded = True
    except Exception as exc:  # noqa: BLE001
        status["atlas_corpus"] = {"reachable": False, "error": str(exc)}
        degraded = True

    if degraded:
        status["status"] = "degraded"
        raise HTTPException(status_code=503, detail=status)
    return status


def _source_out(chunk, question: str) -> SourceOut:
    """Provenance for one context block, with public citation cleanup applied."""
    presented = public_source_event(chunk, question, preview_limit=200)
    if presented["repo"] and presented["path"]:
        source = f"{presented['repo']}/{presented['path']}"
    else:
        source = presented["id"].split("#", 1)[0] or chunk.source
    return SourceOut(
        source=source,
        chunk_index=chunk.chunk_index,
        score=chunk.score,
        preview=presented["preview"],
        id=presented["id"],
        title=presented["title"],
        url=presented["url"],
        doc_type=presented["doc_type"],
        heading=presented["heading"],
        source_class=presented["source_class"],
        source_scope=presented["source_scope"],
        source_lifecycle=presented["source_lifecycle"],
    )


@app.post("/ask", response_model=AskResponse)
async def ask(body: AskRequest) -> AskResponse:
    """Answer a question from the indexed documents, with citations."""
    settings: Settings = app.state.settings
    require_writes_enabled(app.state.write_frozen)
    refusal = public_boundary_refusal(body.question)
    if refusal:
        return AskResponse(
            answer=refusal,
            sources=[],
            model=_active_generation_model(settings),
            prompt_tokens=0,
            completion_tokens=0,
            latency_ms=0,
        )

    # Retrieval is delegated to atlas-corpus; it owns corpus size and
    # emptiness, so the local-collection guard left with the local path.
    top_k = body.top_k or settings.top_k
    started = time.perf_counter()

    try:
        chunks = await retrieve(app.state.http, settings, body.question, top_k)
    except CorpusUnreachable as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                "atlas-corpus is unreachable, so retrieval cannot run; "
                "the Lab status panels at atlas-systems.uk/lab show when "
                "it is back"
            ),
        ) from exc
    try:
        answer, token_meta = await generate_answer(app.state.http, settings, body.question, chunks)
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"generation request failed: {exc}") from exc

    latency_ms = int((time.perf_counter() - started) * 1000)

    return AskResponse(
        answer=answer,
        sources=[_source_out(chunk, body.question) for chunk in chunks],
        model=_active_generation_model(settings),
        prompt_tokens=token_meta["prompt_tokens"],
        completion_tokens=token_meta["completion_tokens"],
        latency_ms=latency_ms,
    )


@app.post("/feedback/failure", response_model=FailureCaptureResponse)
async def feedback_failure(body: FailureCaptureRequest) -> FailureCaptureResponse:
    """Capture a reported live-answer issue as draft-only eval material."""
    settings: Settings = app.state.settings
    require_writes_enabled(app.state.write_frozen)
    if not settings.eval_failure_capture_dir:
        raise HTTPException(status_code=503, detail="failure_capture_not_configured")

    try:
        case_id, out_path = write_failure_capture(
            body,
            out_dir=Path(settings.eval_failure_capture_dir),
            model=settings.llm_model,
        )
    except FailureCaptureError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OSError as exc:
        logger.exception("could not write failure capture")
        raise HTTPException(status_code=503, detail="failure_capture_unavailable") from exc

    logger.info("captured draft failure case %s", case_id)
    return FailureCaptureResponse(stored=True, case_id=case_id, filename=out_path.name)


def _active_generation_model(settings: Settings) -> str:
    if settings.llm_provider.strip().lower() in {"openai", "llama.cpp", "llamacpp"}:
        return settings.openai_model or settings.llm_model
    return settings.llm_model


# /ingest/refresh removed: atlas-corpus is the single ingest surface
# for document retrieval across the estate. Local docs/ and the
# atlas_docs collection are retained for development only; see README.
