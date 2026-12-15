"""Public Ramone answer fixes shared by the lab and the full page.

A short follow-up stays on the previous subject. The weirdest-thing
question is one pick from the retrieved notes, not a ranking. Public
answer text does not show raw emphasis marks, and ADR-0013 is not
cited as docs/acrs.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from app.memory import Turn
from app.retriever import (
    CANONICAL_ADR_0013_PATH,
    CANONICAL_ADR_0013_SOURCE,
    FOLLOW_UP_RULE,
    SYSTEM_PROMPT,
    WEIRDEST_NOTE,
    PublicAnswerFilter,
    RetrievedChunk,
    build_prompt,
    public_source_event,
)
from app.streaming import STREAM_SYSTEM_PROMPT, _build_prompt

BAD_ADR_PATH = "docs/acrs/ADR-0013-estate-wide-evidence-lifecycle.md"
BAD_ADR_SOURCE = f"atlas-infra/{BAD_ADR_PATH}"


def _chunk(text: str, source: str, **kwargs) -> RetrievedChunk:
    return RetrievedChunk(
        text=text,
        source=source,
        chunk_index=kwargs.get("chunk_index", 0),
        score=0.8,
        path=kwargs.get("path", ""),
        title=kwargs.get("title", source),
        repo=kwargs.get("repo", ""),
        id=kwargs.get("id", ""),
    )


def test_short_follow_up_instruction_stays_on_the_previous_subject():
    for prompt in (SYSTEM_PROMPT, STREAM_SYSTEM_PROMPT):
        assert FOLLOW_UP_RULE in prompt
        assert "previous subject" in prompt
        assert "how does it work" in prompt
        assert "Do not switch a short follow-up to how Ramone is wired." in prompt
        assert "blackbox" not in prompt.lower()
        assert "for example" not in prompt.lower()


def test_how_does_it_work_prompt_keeps_the_previous_subject():
    question = "how does it work"
    chunks = [
        _chunk(
            "Blackbox replays recorded public incidents.",
            "notes/overview.md",
            title="overview",
        )
    ]
    prompt = build_prompt(question, chunks)
    streamed = _build_prompt(question, chunks)

    for text in (prompt, streamed):
        assert "Follow-up note:" in text
        assert "Stay on the previous subject" in text
        assert "Do not switch to how Ramone is wired." in text
        assert "Blackbox replays recorded public incidents." in text
        question_line = text.split("Question:", 1)[1]
        assert "how does it work" in question_line.lower()
        assert "how Ramone is wired" not in question_line
    assert "Weirdest note:" not in prompt


def test_weirdest_question_is_a_pick_from_the_notes():
    question = "What's the weirdest thing in your docs?"
    published = "Signal Garden is a published browser project."
    chunks = [_chunk(published, "atlas-systems/writing/signal-garden-browser-dsp/index.html")]
    note = WEIRDEST_NOTE
    prompt = build_prompt(question, chunks)
    streamed = _build_prompt(question, chunks)

    assert "there is no ranked weirdest page" in note
    assert "Ramone's pick, not a ranking" in note
    assert "Do not invent a project that is not in the notes." in note
    assert "Signal Garden" not in note
    assert "Invented Observatory" not in note
    for text in (prompt, streamed):
        assert note in text
        assert published in text
        assert "Invented Observatory" not in text
        assert "Follow-up note:" not in text


def test_short_follow_up_is_an_exact_opening_line():
    from app.retriever import is_short_follow_up

    assert is_short_follow_up("how does it work")
    assert is_short_follow_up("  And how does it work?  ")
    assert is_short_follow_up("how does it work\n\nResolved subject(s): blackbox.")
    assert not is_short_follow_up("How does the CI/CD pipeline work?")
    assert not is_short_follow_up("\n" * 2000)
    assert not is_short_follow_up("how does it work today")


def test_unrelated_question_does_not_ask_for_a_weirdest_pick():
    prompt = build_prompt(
        "What does atlas-corpus do?",
        [_chunk("atlas-corpus is the public estate search service.", "atlas-corpus/README.md")],
    )
    assert "Weirdest note:" not in prompt
    assert "Follow-up note:" not in prompt


def test_emphasis_marks_are_stripped_from_the_answer_stream():
    answer_filter = PublicAnswerFilter()
    parts = [
        answer_filter.push("The RAM is **"),
        answer_filter.push("64 GB"),
        answer_filter.push("**."),
        answer_filter.finish(),
    ]
    assert "".join(parts) == "The RAM is 64 GB."
    assert "**" not in "".join(parts)

    split = PublicAnswerFilter()
    assert split.push("The spec is *") == "The spec is "
    assert split.push("*Ryzen**") == "Ryzen"
    assert split.finish() == ""


def test_bad_adr_citation_uses_the_published_file():
    answer_filter = PublicAnswerFilter()
    text = answer_filter.push(f"See {BAD_ADR_SOURCE} for the lifecycle.")
    text += answer_filter.finish()
    assert "docs/acrs" not in text
    assert CANONICAL_ADR_0013_SOURCE in text

    other = answer_filter.push("docs/acrs/ADR-0007-public-interface.md")
    assert other == "docs/adrs/ADR-0007-public-interface.md"
    assert "ADR-0013" not in other


def test_source_card_stops_citing_docs_acrs_for_adr_0013():
    chunk = SimpleNamespace(
        text="ADR-0013 (**accepted**) records the estate evidence lifecycle. See docs/acrs.",
        source=BAD_ADR_SOURCE,
        chunk_index=0,
        score=0.4,
        repo="atlas-infra",
        path="docs/acrs",
        title="docs/acrs",
        id=f"{BAD_ADR_SOURCE}#0",
        url="",
        doc_type="adr",
        heading="Decision",
        source_class="",
        source_scope="public",
        source_lifecycle="",
    )
    event = public_source_event(chunk, "What is ADR-0013?")
    rendered = json.dumps(event)
    assert "docs/acrs" not in rendered
    assert "**" not in rendered
    assert event["repo"] == "atlas-infra"
    assert event["path"] == CANONICAL_ADR_0013_PATH
    assert event["title"] == CANONICAL_ADR_0013_SOURCE
    assert event["id"] == f"{CANONICAL_ADR_0013_SOURCE}#0"
    assert "accepted" in event["preview"]
    assert CANONICAL_ADR_0013_SOURCE in event["preview"]


def test_prompt_cites_the_published_adr_path():
    chunk = _chunk(
        "ADR-0013 records the estate evidence lifecycle.",
        BAD_ADR_SOURCE,
        path=BAD_ADR_PATH,
        repo="atlas-infra",
        title=BAD_ADR_SOURCE,
    )
    prompt = build_prompt("What is ADR-0013?", [chunk])
    assert "docs/acrs" not in prompt
    assert CANONICAL_ADR_0013_SOURCE in prompt


@pytest.mark.asyncio
async def test_stream_keeps_a_blackbox_follow_up_and_cleans_the_answer(monkeypatch):
    from app.config import Settings
    from app.streaming import AskStreamRequest, _stream_answer

    settings = Settings(llm_provider="ollama", memory_context_turns=6, top_k=4)
    memory_collection = object()

    async def fake_load_history(settings, collection, session_id):
        return [
            Turn(
                role="assistant",
                content="Blackbox replays recorded public incidents.",
                turn_index=1,
                created_at=0.0,
            )
        ]

    async def fake_retrieve(http, settings, question, top_k):
        return [
            SimpleNamespace(
                source=BAD_ADR_SOURCE,
                chunk_index=0,
                text="ADR-0013 is **accepted**. The CPU line is **64 GB**.",
                repo="atlas-infra",
                path="docs/acrs",
                title="docs/acrs",
                id=f"{BAD_ADR_SOURCE}#0",
            )
        ]

    async def fake_append_turn(*args, **kwargs):
        return None

    monkeypatch.setattr("app.streaming.get_memory_collection", lambda settings: memory_collection)
    monkeypatch.setattr("app.streaming.load_history", fake_load_history)
    monkeypatch.setattr("app.streaming.retrieve", fake_retrieve)
    monkeypatch.setattr("app.streaming.append_turn", fake_append_turn)

    class FakeChatResponse:
        status_code = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def aiter_lines(self):
            yield json.dumps(
                {"message": {"content": "Blackbox **records** incidents. See docs/acrs."}, "done": True}
            )

        async def aread(self):
            return b""

    class FakeHttp:
        def __init__(self):
            self.payload = None

        def stream(self, method, url, json, timeout, headers=None):  # noqa: A002
            self.payload = {"method": method, "url": url, "json": json, "timeout": timeout}
            return FakeChatResponse()

    http = FakeHttp()
    body = AskStreamRequest(
        question="how does it work",
        session_id="110e8400-e29b-41d4-a716-446655440000",
    )
    events = []
    async for chunk in _stream_answer(http, settings, object(), body):
        text = chunk.decode("utf-8").strip()
        if text.startswith("data: "):
            events.append(json.loads(text.removeprefix("data: ")))

    messages = http.payload["json"]["messages"]
    assert FOLLOW_UP_RULE in messages[0]["content"]
    assert "Blackbox replays recorded public incidents." in messages[1]["content"]
    user = messages[-1]["content"]
    assert "Stay on the previous subject" in user
    assert "how Ramone is wired" not in user.split("Question:", 1)[1]
    rendered = json.dumps(events)
    assert "docs/acrs" not in rendered
    assert "**" not in rendered
    answer = "".join(event.get("text", "") for event in events if event["type"] == "token")
    assert answer == f"Blackbox records incidents. See {CANONICAL_ADR_0013_SOURCE}."
    source = events[0]["sources"][0]
    assert source["path"] == CANONICAL_ADR_0013_PATH
    assert source["title"] == CANONICAL_ADR_0013_SOURCE
