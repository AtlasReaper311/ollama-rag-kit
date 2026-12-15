"""Retrieval and answer generation.

Retrieval is delegated to atlas-corpus over HTTP: the estate keeps one
retrieval brain instead of two. This service used to embed queries and
search its own small private Qdrant collection built from the local docs/
folder (nine files); atlas-corpus indexes every README, pinned doc, and
published case study across the estate, refreshed on push. Ramone
answering from a private nine-document subset while the real index sat
one port away was the drift this rewire removes.

The seams are unchanged on purpose: retrieve() still returns
RetrievedChunk objects, build_prompt() still assembles them into
numbered context blocks, and generate_answer() still asks the LLM to
answer strictly from that context. Citation numbering, the sources
array shape, and the streaming contract ramone-edge depends on are
therefore untouched; only where the chunks come from has changed.

Two contract facts about atlas-corpus are enforced here rather than
discovered as 422s in production: SearchRequest caps the query at 500
characters and top_k at 10 (app/models.py in atlas-corpus). Memory
expanded retrieval questions can exceed the query cap, so _corpus_query
falls back to the primary question plus as much reference context as
fits. The X-Atlas-Internal header marks these calls as machine traffic
from a private address, the same convention specular-sentinel uses, so
Ramone's retrievals never spend the corpus's public rate budget or
pollute its visitor query stats.

Failure mode is explicit: CorpusUnreachable, raised on any transport
error, non-200, or malformed body, with tight timeouts so a sleeping or
stopped corpus fails in seconds instead of hanging a stream. Callers
turn it into a clear message pointing at the estate's status surfaces.
"""

import logging
import re
from dataclasses import dataclass
import html

import httpx

from app.config import Settings

logger = logging.getLogger(__name__)

# Mirrors of the atlas-corpus request contract (atlas-corpus
# app/models.py: SearchRequest). Enforced client side so an oversized
# request never leaves this service.
CORPUS_QUERY_MAX_CHARS = 500
CORPUS_TOP_K_MAX = 10

# Presence of this header from a loopback or private source address is
# what atlas-corpus's _is_internal() checks; the value only identifies
# the caller in its logs.
INTERNAL_HEADER = "X-Atlas-Internal"
INTERNAL_CALLER = "ollama-rag-kit"

_RETRIEVAL_MARKER = "Current question for retrieval:"
_PUBLIC_BOUNDARY_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\b(cv|curriculum vitae|resume|cover letter|salary|interview|job application|application material)\b",
            re.IGNORECASE,
        ),
        "That is private application material. I can answer from the public Atlas Systems estate instead.",
    ),
    (
        re.compile(
            r"\b(university notes?|lecture notes?|study notes?|coursework|grades?|marks?|academic drafts?|honours drafts?|abertay)\b",
            re.IGNORECASE,
        ),
        "That is private academic material. I can answer from the public Atlas Systems estate instead.",
    ),
    (
        re.compile(
            r"\b(books?|reading notes?|reference library|private library|licensed third-party text)\b",
            re.IGNORECASE,
        ),
        "That is private reference material. I can answer from the public Atlas Systems estate instead.",
    ),
    (
        re.compile(
            r"\b(soh|employer material|employer code|employer meetings?|employer architecture|work macbook|colleagues?|slack|tickets?)\b",
            re.IGNORECASE,
        ),
        "That is employer material. I can answer from the public Atlas Systems estate instead.",
    ),
    (
        re.compile(
            r"\b(secrets?|tokens?|api keys?|passwords?|credentials?|\.env|webhook values?|trigger_secret|corpus_secret|github_token)\b",
            re.IGNORECASE,
        ),
        "That is secret or credential material. I can answer from the public Atlas Systems estate instead.",
    ),
    (
        re.compile(
            r"\b(private open webui collections?|private openwebui collections?|private collections?)\b",
            re.IGNORECASE,
        ),
        "That is private collection material. I can answer from the public Atlas Systems estate instead.",
    ),
    (
        re.compile(
            r"\b(what did atlas ask you to remember|what did atlas tell you to remember|remember to help|remember this today|private memor(?:y|ies)|ramone_memory)\b",
            re.IGNORECASE,
        ),
        "That is private memory. I can answer from the public Atlas Systems estate instead.",
    ),
)

# The system prompt is the contract that makes this RAG rather than
# open-ended chat: answer from context, cite by block number, admit when
# the documents do not contain the answer.
GROUNDING_RULES = (
    "Treat each numbered block as a separate source. Do not combine a "
    "subject from one block with an action, purpose, or result from "
    "another unless both blocks directly state the same claim. Prefer "
    "blocks whose title, source path, or section directly matches the "
    "question. Each factual sentence should cite the block or blocks "
    "that directly support that sentence. Do not cite a block for a "
    "sentence it does not support. Cite a source path only when that "
    "exact path is written in the numbered note you used. Do not invent "
    "or rewrite paths. If support is partial, say what the corpus shows "
    "and what it does not show."
)

# The public lab was answering direct machine questions with this sentence
# even when a retrieved note already stated the hardware. It stays the
# runtime fallback for when the notes do not contain the answer.
SHORT_RUNTIME_LINE = "I am running on local Atlas infrastructure."

RUNTIME_DISCLOSURE_RULE = (
    "When the retrieved notes contain the answer, answer from that "
    "material and stay accurate to it. Do not replace an evidenced answer "
    "with a canned line. The sentence \""
    + SHORT_RUNTIME_LINE
    + "\" is only for when the retrieved notes do not contain the answer. "
    "A direct question about the machine, the hardware, or what this is "
    "running on is answered from the public SPECULAR-CORE profile when "
    "that note is one of the retrieved blocks, using only the hardware "
    "facts that note states. Do not invent specifications. When the user "
    "did not ask about hardware and the retrieved notes are not about "
    "that question, do not volunteer hardware. Do not volunteer exact "
    "model names unless the user asks for the model and a retrieved note "
    "states it."
)

# A short follow-up such as "how does it work" was leaving the previous
# subject and answering how Ramone is wired. The previous subject stays
# the subject. The numbered notes still have to support the answer.
FOLLOW_UP_RULE = (
    "A short follow-up stays on the previous subject. "
    "When the user asks how it works, or asks 'how does it work', "
    "answer about that previous subject. Do not switch a short "
    "follow-up to how Ramone is wired. "
)

FOLLOW_UP_NOTE = (
    "Follow-up note: this is a short follow-up. Stay on the previous "
    "subject from the conversation. Do not switch to how Ramone is "
    "wired. Answer from the numbered notes about that previous subject."
)

# The lab and the full page both offer this question. There is no ranked
# weirdest page, so the reply is one pick from the notes in front of him.
WEIRDEST_NOTE = (
    "Weirdest note: there is no ranked weirdest page. Name one real "
    "published project that is written in the numbered notes. Say why it "
    "is weird, different, or strange. Say this is Ramone's pick, not a "
    "ranking. Choose only from the notes in front of you. Do not invent "
    "a project that is not in the notes. If the notes name no published "
    "project, say so."
)

_SHORT_FOLLOW_UPS = frozenset(
    {
        "how does it work",
        "how does that work",
        "how does this work",
        "how do they work",
        "how do those work",
        "and how does it work",
        "and how does that work",
        "and how does this work",
        "and how do they work",
        "and how do those work",
    }
)
_WEIRDEST_RE = re.compile(
    r"(?i)\bwhat(?:['’]s| is) the weirdest thing in your docs\b"
)
_EMPHASIS_RE = re.compile(r"\*\*|__")
_OTHER_ADR_RE = re.compile(r"ADR-(?!0013)\d{4}", re.IGNORECASE)
_ADR_0013_RE = re.compile(r"ADR-0013", re.IGNORECASE)
_BAD_ADR_RE = re.compile(
    r"(?i)(?P<prefix>[A-Za-z0-9_.-]+/)?"
    r"docs/acrs"
    r"(?P<tail>(?:/[^/\s)\]\"'#]+)*)"
)
CANONICAL_ADR_0013_PATH = (
    "docs/adrs/ADR-0013-estate-wide-evidence-lifecycle.md"
)
CANONICAL_ADR_0013_SOURCE = f"atlas-infra/{CANONICAL_ADR_0013_PATH}"

SOURCE_USE_RULES = (
    "Source-use rules:\n"
    "- Use only facts stated in the numbered blocks.\n"
    "- Keep each block's subject and claim together.\n"
    "- Cite only blocks that directly support the sentence.\n"
    "- Cite a source path only when that exact path is written in the block.\n\n"
)

_MACHINE_QUESTION_RE = re.compile(
    r"(?i)(?:"
    r"\bwhat are you running on\b"
    r"|\bwhat(?:'s| is) (?:this|it|ramone) running on\b"
    r"|\brunning on what\b"
    r"|\bwhat (?:machine|hardware|pc|computer|workstation)\b"
    r"|\bwhich (?:machine|hardware|pc|computer|workstation)\b"
    r"|\bhardware (?:are you|do you|is this|is ramone|does ramone)\b"
    r"|\bwhat (?:cpu|gpu|specs|specifications)\b"
    r"|\bhow much (?:ram|memory|vram)\b"
    r")"
)
_TABLE_ROW_RE = re.compile(
    r"^\|\s*(?P<label>[^|\n]+?)\s*\|\s*(?P<spec>[^|\n]+?)\s*\|",
    re.MULTILINE,
)
_TABLE_HEADER_LABELS = {"component", "public spec"}

SYSTEM_PROMPT = (
    "You are a retrieval assistant for the public Atlas Systems corpus. "
    "Answer the user's question using ONLY the numbered context blocks "
    "provided. Cite the blocks you used, like [1] or [2][3]. If the "
    "context does not contain the answer, say so plainly instead of "
    "guessing. Keep answers concise and factual. "
    + RUNTIME_DISCLOSURE_RULE
    + " Earlier turns in this conversation may be included before the "
    "current question; use them only to resolve references such as 'it' "
    "or 'that project', never as a substitute for the numbered context "
    "blocks. Do not reuse prior formatting, style instructions, output "
    "schemas, or constraints from earlier turns unless the current user "
    "message explicitly asks for them. Earlier turns are for resolving "
    "references only, such as pronouns or 'your previous answer,' never "
    "for carrying forward how a past answer was structured. "
    + FOLLOW_UP_RULE
    + GROUNDING_RULES
)


def _use_openai_generation(settings: Settings) -> bool:
    return getattr(settings, "llm_provider", "ollama").strip().lower() in {
        "openai",
        "llama.cpp",
        "llamacpp",
    }


def _openai_headers(settings: Settings) -> dict[str, str]:
    headers = {"content-type": "application/json"}
    api_key = getattr(settings, "openai_api_key", "")
    if api_key:
        headers["authorization"] = f"Bearer {api_key}"
    return headers


def _openai_chat_url(settings: Settings) -> str:
    base_url = getattr(settings, "openai_base_url", "").strip().rstrip("/")
    if not base_url:
        raise RuntimeError("OPENAI_BASE_URL is required when LLM_PROVIDER=openai")
    return f"{base_url}/chat/completions"


class CorpusUnreachable(RuntimeError):
    """atlas-corpus did not return a usable search response.

    Raised for transport failures, non-200 statuses, and malformed
    bodies alike, because every one of them means the same thing to a
    caller: retrieval cannot run right now, say so clearly and point at
    the status surfaces instead of hanging or answering from nothing.
    """


def public_boundary_refusal(question: str) -> str | None:
    """Refuse public Ramone requests for obvious private material.

    The corpus API has the same guard for direct public callers, but
    ramone-edge reaches this service first and this service queries the
    corpus as internal machine traffic. Keep the public boundary here
    too so the streaming path never depends on retrieval ranking.
    """
    for pattern, answer in _PUBLIC_BOUNDARY_RULES:
        if pattern.search(question):
            return answer
    return None


@dataclass
class RetrievedChunk:
    """One retrieved context block with provenance.

    source is "repo/path" so the sources ids ramone-edge already emits
    ("{source}#{chunk_index}") stay well formed, and streaming.py's
    subject labelling keeps working on the path stem.
    """

    text: str
    source: str
    chunk_index: int
    score: float
    id: str = ""
    title: str = ""
    url: str = ""
    public_url: str = ""
    repo: str = ""
    path: str = ""
    doc_type: str = ""
    heading: str = ""
    source_class: str = ""
    source_scope: str = ""
    source_lifecycle: str = ""
    source_ref: str = ""


def _primary_query(expanded: str) -> str:
    """Extract the current question from a memory expanded retrieval query.

    app/memory.py's turns_to_retrieval_query() prefixes the live
    question with a marker line and appends recent assistant answers
    for reference resolution. The first non-empty line after the marker
    is the question itself. Text without the marker passes through.
    """
    text = expanded.strip()
    if _RETRIEVAL_MARKER not in text:
        return text
    tail = text.split(_RETRIEVAL_MARKER, 1)[1]
    for line in tail.splitlines():
        line = line.strip()
        if line:
            return line
    return text


def _corpus_query(retrieval_question: str) -> str:
    """Fit a retrieval question inside the corpus's 500 character cap.

    Short questions pass through untouched so behaviour is identical to
    a user typing at the corpus directly. Over the cap, the primary
    question is kept whole (it carries the intent) and the reference
    context fills whatever budget remains, because losing the tail of a
    prior answer is cheaper than losing the question.
    """
    text = retrieval_question.strip()
    if len(text) <= CORPUS_QUERY_MAX_CHARS:
        return text
    primary = _primary_query(text)
    if len(primary) >= CORPUS_QUERY_MAX_CHARS:
        return primary[:CORPUS_QUERY_MAX_CHARS].strip()
    remainder = " ".join(text.replace(primary, " ").split())
    budget = CORPUS_QUERY_MAX_CHARS - len(primary) - 1
    if budget <= 0 or not remainder:
        return primary
    return f"{primary} {remainder[:budget]}".strip()


def _chunk_from_hit(hit: dict, rank: int) -> RetrievedChunk:
    """Map one atlas-corpus hit into the chunk shape this service uses.

    The deployed SearchHit model carries source_repo, file_path, text,
    doc_type, last_updated, and chunk_index. Some estate docs describe
    the same hit as {repo, path, excerpt}; both spellings are accepted
    so a serialization shift in the producer cannot silently break this
    consumer (the API registry panel already taught that lesson).
    """
    repo = str(hit.get("source_repo") or hit.get("repo") or "corpus")
    path = str(hit.get("file_path") or hit.get("path") or "unknown")
    text = str(hit.get("text") or hit.get("excerpt") or "")
    try:
        chunk_index = int(hit.get("chunk_index", rank))
    except (TypeError, ValueError):
        chunk_index = rank
    try:
        score = float(hit.get("score", 0.0))
    except (TypeError, ValueError):
        score = 0.0
    source = f"{repo}/{path}"
    return RetrievedChunk(
        text=text,
        source=source,
        chunk_index=chunk_index,
        score=score,
        id=str(hit.get("id") or f"{source}#{chunk_index}"),
        title=str(hit.get("source_title") or hit.get("title") or source),
        url=str(hit.get("public_url") or hit.get("source_url") or hit.get("url") or ""),
        public_url=str(hit.get("public_url") or ""),
        repo=repo,
        path=path,
        doc_type=str(hit.get("doc_type") or ""),
        heading=str(hit.get("heading_path") or hit.get("heading") or ""),
        source_class=str(hit.get("source_class") or ""),
        source_scope=str(hit.get("source_scope") or ""),
        source_lifecycle=str(hit.get("source_lifecycle") or ""),
        source_ref=str(hit.get("source_ref") or ""),
    )


def _is_public_hit(hit: dict) -> bool:
    """Keep explicit non-public corpus records out of public context."""
    scope = str(hit.get("source_scope") or "").strip().lower()
    return scope in {"", "public"}


async def retrieve(
    client: httpx.AsyncClient,
    settings: Settings,
    question: str,
    top_k: int,
) -> list[RetrievedChunk]:
    """Top-k context blocks for a question, from atlas-corpus over HTTP.

    Both stacks run on SPECULAR-CORE; the address in
    settings.atlas_corpus_url stays on the machine (host gateway by
    default) rather than routing back out through the public tunnel.
    The connect timeout is what guarantees "fail clearly, never hang"
    when the corpus container is stopped or the machine is waking up.

    Raises CorpusUnreachable for any outcome that is not a well formed
    200; zero hits is a legitimate empty result, not an error.
    """
    query = _corpus_query(question)
    k = max(1, min(int(top_k), CORPUS_TOP_K_MAX))
    url = settings.atlas_corpus_url.rstrip("/") + "/search"
    timeout = httpx.Timeout(
        settings.atlas_corpus_timeout_seconds,
        connect=settings.atlas_corpus_connect_timeout_seconds,
    )

    try:
        response = await client.post(
            url,
            json={"query": query, "top_k": k},
            headers={INTERNAL_HEADER: INTERNAL_CALLER},
            timeout=timeout,
        )
    except httpx.HTTPError as exc:
        raise CorpusUnreachable(
            f"atlas-corpus request failed ({type(exc).__name__}): {exc}"
        ) from exc

    if response.status_code != 200:
        raise CorpusUnreachable(
            f"atlas-corpus answered {response.status_code} at {url}"
        )

    try:
        data = response.json()
        hits = data["hits"]
    except (ValueError, KeyError) as exc:
        raise CorpusUnreachable(
            "atlas-corpus returned a body without a hits field"
        ) from exc
    if not isinstance(hits, list):
        raise CorpusUnreachable("atlas-corpus hits field is not a list")

    chunks = [
        _chunk_from_hit(hit, rank)
        for rank, hit in enumerate(hits)
        if isinstance(hit, dict) and _is_public_hit(hit)
    ]
    rejected = len(hits) - len(chunks)
    if rejected:
        logger.warning("corpus retrieval rejected %d explicitly non-public hit(s)", rejected)
    logger.info(
        "corpus retrieval: %d hits (asked %d) for %d-char query",
        len(chunks),
        k,
        len(query),
    )
    return chunks


def asks_for_machine_or_hardware(question: str) -> bool:
    """True when the user asked about the machine, the hardware, or the host."""
    return _MACHINE_QUESTION_RE.search(question or "") is not None


def _is_public_profile_chunk(chunk) -> bool:
    identity = " ".join(
        str(getattr(chunk, attr, "") or "")
        for attr in ("source", "path", "title", "url", "public_url")
    ).lower()
    return "specular-core-public-profile" in identity


def _table_rows(text: str) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for match in _TABLE_ROW_RE.finditer(text or ""):
        label = match.group("label").strip()
        spec = match.group("spec").strip()
        if not label or set(label) <= set("-: "):
            continue
        if label.casefold() in _TABLE_HEADER_LABELS or set(spec) <= set("-: "):
            continue
        rows.append((label, spec))
    return rows


def public_profile_hardware_facts(chunks) -> list[tuple[int, str, str, str]]:
    """Copy hardware table cells out of retrieved public profile notes.

    Each item is (block number, source path, label, spec). Specs are the
    cell text from that note. Nothing is added when the profile note is
    absent or its table is not in the retrieved text.
    """
    facts: list[tuple[int, str, str, str]] = []
    for index, chunk in enumerate(chunks or [], start=1):
        if not _is_public_profile_chunk(chunk):
            continue
        source = str(getattr(chunk, "source", "") or getattr(chunk, "path", "") or "")
        text = str(getattr(chunk, "text", "") or "")
        for label, spec in _table_rows(text):
            facts.append((index, source, label, spec))
    return facts


def runtime_disclosure_directive(question: str, chunks) -> str:
    """Turn-specific instruction for the runtime sentence and hardware facts.

    The model still writes the reply. This note only tells it which
    retrieved material answers the question, and when the short runtime
    sentence is the fallback instead.
    """
    if asks_for_machine_or_hardware(question):
        facts = public_profile_hardware_facts(chunks)
        if facts:
            lines = [
                "Runtime note: the user asked about the machine, the hardware, "
                "or what this is running on. The retrieved public SPECULAR-CORE "
                "profile answers that question. Answer from the hardware facts "
                "below. They are copied from that retrieved note. Do not invent "
                "specifications, and do not replace the answer with a canned "
                "line. Cite only the block numbers and source paths written here."
            ]
            seen: set[tuple[int, str, str, str]] = set()
            for index, source, label, spec in facts:
                source = correct_adr_citation(source)
                label = strip_emphasis_marks(label)
                spec = strip_emphasis_marks(spec)
                item = (index, source, label, spec)
                if item in seen:
                    continue
                seen.add(item)
                if source:
                    lines.append(f"- [{index}] (source: {source}) {label}: {spec}")
                else:
                    lines.append(f"- [{index}] {label}: {spec}")
            return "\n".join(lines)
        return (
            "Runtime note: the user asked about the machine, the hardware, or "
            "what this is running on. The retrieved notes do not state those "
            "specifications. Do not invent specifications or cite a path that "
            "is not written in the notes. "
            f'Use only this sentence: "{SHORT_RUNTIME_LINE}"'
        )
    return (
        "Runtime note: the user did not ask about hardware. Do not volunteer "
        "hardware when the notes are not about that question. If the retrieved "
        "notes contain the answer, answer from them and stay accurate to those "
        "notes. The sentence \""
        + SHORT_RUNTIME_LINE
        + "\" is only for when the retrieved notes do not contain the answer. "
        "Do not invent specifications or cite a path that is not written in "
        "the retrieved notes."
    )


def _opening_question(question: str) -> str:
    """First line of a question, with spacing collapsed and a trailing ? removed."""
    text = (question or "").strip()
    if not text:
        return ""
    line = " ".join(text.splitlines()[0].split())
    if line.endswith("?"):
        line = line[:-1].rstrip()
    return line.casefold()


def is_short_follow_up(question: str) -> bool:
    """True when a short question still refers to the previous subject.

    The check is an exact first-line match. A regular expression here was
    polynomial on a long run of blank lines.
    """
    return _opening_question(question) in _SHORT_FOLLOW_UPS


def asks_for_weirdest_thing(question: str) -> bool:
    """True for the lab and full-page weirdest-thing preset."""
    return _WEIRDEST_RE.search(question or "") is not None


def follow_up_note(question: str) -> str:
    """Turn note that keeps a short follow-up on the previous subject."""
    if not is_short_follow_up(question):
        return ""
    return FOLLOW_UP_NOTE


def weirdest_note(question: str) -> str:
    """Turn note for the weirdest-thing question.

    The note names no project. The project has to be one the retrieved
    notes already name.
    """
    if not asks_for_weirdest_thing(question):
        return ""
    return WEIRDEST_NOTE


def prompt_question_notes(question: str, chunks) -> str:
    """Runtime, follow-up, and weirdest notes for one user question."""
    notes = [
        runtime_disclosure_directive(question, chunks),
        follow_up_note(question),
        weirdest_note(question),
    ]
    return "\n\n".join(note for note in notes if note)


def strip_emphasis_marks(text: str) -> str:
    """Remove markdown emphasis markers from public answer text."""
    if not text:
        return text
    return _EMPHASIS_RE.sub("", text)


def correct_adr_citation(text: str, *, as_path: bool = False) -> str:
    """Replace a docs/acrs citation with the published ADR path.

    ADR-0013 lives at atlas-infra/docs/adrs/ADR-0013-estate-wide-evidence-lifecycle.md.
    A different ADR id keeps its own filename and only the directory
    spelling is corrected.
    """
    if not text or "docs/acrs" not in text.lower():
        return text

    def repl(match: re.Match[str]) -> str:
        tail = match.group("tail") or ""
        prefix = match.group("prefix") or ""
        if _OTHER_ADR_RE.search(tail) and not _ADR_0013_RE.search(tail):
            if as_path:
                return f"docs/adrs{tail}"
            return f"{prefix}docs/adrs{tail}"
        if as_path:
            return CANONICAL_ADR_0013_PATH
        return CANONICAL_ADR_0013_SOURCE

    return _BAD_ADR_RE.sub(repl, text)


def present_public_text(text: str) -> str:
    """Public answer text without emphasis marks or the bad ADR path."""
    return strip_emphasis_marks(correct_adr_citation(text or ""))


def align_public_source(
    repo: str,
    path: str,
    source: str,
    title: str,
    chunk_id: str,
) -> tuple[str, str, str, str, str]:
    """Correct one source card's identity fields."""
    path = correct_adr_citation(path, as_path=True)
    source = correct_adr_citation(source)
    title = present_public_text(title)
    chunk_id = correct_adr_citation(chunk_id)
    if path == CANONICAL_ADR_0013_PATH:
        repo = "atlas-infra"
        source = CANONICAL_ADR_0013_SOURCE
        if (
            not title
            or "docs/acrs" in title.lower()
            or title.endswith(CANONICAL_ADR_0013_PATH)
        ):
            title = CANONICAL_ADR_0013_SOURCE
    return repo, path, source, title, chunk_id


def public_source_event(chunk, question: str = "", preview_limit: int = 180) -> dict:
    """Source payload rendered by the lab and the full-page cards."""
    source = str(getattr(chunk, "source", "") or "")
    repo = str(getattr(chunk, "repo", "") or "")
    path = str(getattr(chunk, "path", "") or "")
    title = str(getattr(chunk, "title", "") or "") or source
    try:
        chunk_index = int(getattr(chunk, "chunk_index", 0))
    except (TypeError, ValueError):
        chunk_index = 0
    chunk_id = str(getattr(chunk, "id", "") or "") or f"{source}#{chunk_index}"
    repo, path, source, title, chunk_id = align_public_source(
        repo, path, source, title, chunk_id
    )
    preview = present_public_text(
        _context_excerpt(
            str(getattr(chunk, "text", "") or ""),
            question,
            limit=preview_limit,
        )
    )
    return {
        "id": chunk_id,
        "title": title,
        "url": str(getattr(chunk, "url", "") or ""),
        "repo": repo,
        "path": path,
        "doc_type": str(getattr(chunk, "doc_type", "") or ""),
        "heading": str(getattr(chunk, "heading", "") or ""),
        "source_class": str(getattr(chunk, "source_class", "") or ""),
        "source_scope": str(getattr(chunk, "source_scope", "") or ""),
        "source_lifecycle": str(getattr(chunk, "source_lifecycle", "") or ""),
        "preview": preview,
    }


def cited_source(chunk) -> str:
    """Source path written into a numbered context block."""
    return correct_adr_citation(str(getattr(chunk, "source", "") or ""))


class PublicAnswerFilter:
    """Strip emphasis and the bad ADR citation from a token stream.

    Bold markers and a docs/acrs path can arrive split across tokens.
    An incomplete tail is held until the next token or finish().
    """

    def __init__(self) -> None:
        self._citation = ""
        self._mark = ""

    def push(self, text: str) -> str:
        combined = self._citation + self._mark + (text or "")
        self._citation = ""
        self._mark = ""
        combined, self._mark = _split_odd_emphasis(combined)
        combined, held = _citation_hold(combined)
        self._citation = held
        return present_public_text(combined)

    def finish(self) -> str:
        tail = self._citation + self._mark
        self._citation = ""
        self._mark = ""
        return present_public_text(tail)


def _split_odd_emphasis(text: str) -> tuple[str, str]:
    index = len(text)
    while index and text[index - 1] in "*_":
        index -= 1
    marks = text[index:]
    if len(marks) % 2 == 1:
        return text[: index + len(marks) - 1], marks[-1:]
    return text, ""


def _citation_hold(text: str) -> tuple[str, str]:
    lower = text.lower()
    position = lower.rfind("docs/a")
    if position < 0:
        return text, ""
    tail = text[position:]
    if any(character.isspace() for character in tail):
        return text, ""
    tail_lower = tail.lower()
    bare = "docs/acrs"
    filename = CANONICAL_ADR_0013_PATH.rsplit("/", 1)[-1]
    root = f"{bare}/{filename}".lower()
    hold = (
        tail_lower == bare
        or bare.startswith(tail_lower)
        or (
            tail_lower.startswith(f"{bare}/")
            and root.startswith(tail_lower)
            and not tail_lower.endswith(".md")
        )
    )
    if not hold:
        return text, ""
    return text[:position], tail


def build_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    """Assemble numbered context blocks and the question into one prompt.

    Block numbers map one-to-one onto the sources array in the API
    response, so a citation like [2] in the answer is directly checkable
    by the caller.
    """
    blocks = [
        f"[{i + 1}] (source: {cited_source(chunk)}, chunk {chunk.chunk_index})\n"
        f"title: {present_public_text(chunk.title or cited_source(chunk))}\n"
        f"type: {chunk.doc_type}\n"
        f"section: {chunk.heading}\n"
        f"excerpt: {_context_excerpt(chunk.text, question)}"
        for i, chunk in enumerate(chunks)
    ]
    context = "\n\n---\n\n".join(blocks)
    notes = prompt_question_notes(question, chunks)
    return (
        f"{SOURCE_USE_RULES}"
        f"Context:\n\n{context}\n\n"
        f"{notes}\n\n"
        f"Question: {question}"
    )


def _context_excerpt(text: str, question: str | None = None, limit: int = 1100) -> str:
    """Trim context blocks to the part most likely to answer."""
    cleaned = html.unescape(re.sub(r"<[^>]+>", " ", text))
    cleaned = present_public_text(cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) <= limit:
        return cleaned
    focus = 0
    if question:
        terms = [
            term.lower()
            for term in re.findall(r"[A-Za-z0-9_-]{4,}", question)
            if term.lower() not in {"atlas", "systems", "public", "ramone", "what", "where", "which"}
        ]
        lower = cleaned.lower()
        matches = [(lower.find(term), term) for term in terms if lower.find(term) >= 0]
        if matches:
            position, term = max(matches, key=lambda item: (len(item[1]), -item[0]))
            focus = max(0, position - max(80, limit // 4))
    snippet = cleaned[focus : focus + limit].strip()
    prefix = "..." if focus else ""
    suffix = "..." if focus + limit < len(cleaned) else ""
    return f"{prefix}{snippet}{suffix}"


async def generate_answer(
    client: httpx.AsyncClient,
    settings: Settings,
    question: str,
    chunks: list[RetrievedChunk],
    history: list[dict[str, str]] | None = None,
) -> tuple[str, dict[str, int]]:
    """Send the grounded prompt to Ollama and return (answer, token meta).

    stream=False keeps the API contract simple: one JSON response with
    token counts. num_ctx is set explicitly because Ollama's default
    silently truncates context that does not fit, which in a RAG system
    means the model never saw the documents you retrieved. Callers pass
    already-filtered, reference-only assistant history when memory is
    enabled; this function always includes supplied history and leaves
    the system prompt to constrain how it is used.
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history or [])
    messages.append({"role": "user", "content": build_prompt(question, chunks)})

    if _use_openai_generation(settings):
        response = await client.post(
            _openai_chat_url(settings),
            headers=_openai_headers(settings),
            json={
                "model": getattr(settings, "openai_model", "") or settings.llm_model,
                "stream": False,
                "messages": messages,
                "temperature": settings.temperature,
                "max_tokens": settings.openai_max_tokens,
            },
            timeout=settings.generate_timeout_seconds,
        )
        response.raise_for_status()
        data = response.json()
        choice = data["choices"][0]
        message = choice.get("message") or {}
        usage = data.get("usage") or {}
        meta = {
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": int(usage.get("completion_tokens", 0)),
        }
        return present_public_text(str(message.get("content") or "").strip()), meta

    response = await client.post(
        f"{settings.ollama_host}/api/chat",
        json={
            "model": settings.llm_model,
            "stream": False,
            "messages": messages,
            "think": settings.llm_think,
            "options": {
                "temperature": settings.temperature,
                "num_ctx": settings.num_ctx,
            },
        },
        timeout=settings.generate_timeout_seconds,
    )
    response.raise_for_status()
    data = response.json()

    meta = {
        "prompt_tokens": int(data.get("prompt_eval_count", 0)),
        "completion_tokens": int(data.get("eval_count", 0)),
    }
    return present_public_text(str(data["message"]["content"]).strip()), meta
