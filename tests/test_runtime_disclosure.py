"""Runtime disclosure follows the retrieved notes.

The short infrastructure sentence used to be the answer to a direct
machine question. It is now the fallback for when the retrieved notes
do not contain the answer. A machine question whose context includes
the public SPECULAR-CORE profile is answered from that note's hardware
table, and from nowhere else.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.retriever import (
    RUNTIME_DISCLOSURE_RULE,
    SHORT_RUNTIME_LINE,
    RetrievedChunk,
    build_prompt,
    runtime_disclosure_directive,
)
from app.streaming import STREAM_SYSTEM_PROMPT, _build_prompt

FIXTURE = Path(__file__).parent / "fixtures" / "runtime_disclosure.json"
DECOY_SOURCE = "atlas-infra/docs/adrs/ADR-0013-estate-wide-evidence-lifecycle.md"
DECOY_TEXT = (
    "ADR-0013 records the estate evidence lifecycle. "
    "This note states no machine specifications."
)


def _fixture():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def _chunk(text: str, source: str, index: int = 0) -> RetrievedChunk:
    return RetrievedChunk(
        text=text,
        source=source,
        chunk_index=index,
        score=0.8,
        path=source.split("/", 1)[-1],
        title=source,
    )


def _profile_chunks(payload) -> list[RetrievedChunk]:
    return [
        _chunk(DECOY_TEXT, DECOY_SOURCE, 0),
        _chunk(payload["profile_note"], payload["profile_source"], 1),
    ]


def test_fixture_facts_are_copied_from_the_profile_note():
    payload = _fixture()
    note = payload["profile_note"]
    assert payload["short_runtime_line"] == SHORT_RUNTIME_LINE
    assert payload["required_profile_facts"]
    for fact in payload["required_profile_facts"]:
        assert fact in note
    assert "docs/acrs" not in note
    assert "128 GB" not in note


def test_prompts_use_the_short_line_only_when_notes_lack_the_answer():
    assert SHORT_RUNTIME_LINE in RUNTIME_DISCLOSURE_RULE
    assert "only the fallback when the numbered blocks do not cover the question" in RUNTIME_DISCLOSURE_RULE
    assert "Do not invent specifications" in RUNTIME_DISCLOSURE_RULE
    assert "do not volunteer hardware" in RUNTIME_DISCLOSURE_RULE
    for prompt in (RUNTIME_DISCLOSURE_RULE, STREAM_SYSTEM_PROMPT):
        assert "Describe the runtime as local Atlas infrastructure unless" not in prompt
        assert "for example" not in prompt.lower()
    assert RUNTIME_DISCLOSURE_RULE in STREAM_SYSTEM_PROMPT


@pytest.mark.parametrize(
    "question",
    [
        "what are you running on?",
        "what hardware is this?",
        "what machine is this?",
    ],
)
def test_direct_machine_question_with_profile_returns_profile_hardware(question):
    payload = _fixture()
    chunks = _profile_chunks(payload)
    directive = runtime_disclosure_directive(question, chunks)
    prompt = build_prompt(question, chunks)
    streamed = _build_prompt(question, chunks)

    assert "Answer from the hardware facts" in directive
    assert "do not replace the answer with a canned line" in directive.lower()
    assert SHORT_RUNTIME_LINE not in directive
    assert payload["profile_source"] in directive
    assert "docs/acrs" not in directive
    assert DECOY_SOURCE not in directive
    for fact in payload["required_profile_facts"]:
        assert fact in directive
        assert fact in prompt
        assert fact in streamed
    fact_lines = [line for line in directive.splitlines() if line.startswith("- [")]
    assert fact_lines
    assert all(payload["profile_source"] in line for line in fact_lines)
    assert all(line.startswith("- [2] ") for line in fact_lines)


def test_question_that_does_not_ask_for_hardware_keeps_the_short_line():
    payload = _fixture()
    case = next(
        item for item in payload["cases"] if item["id"] == "question-does-not-ask-for-hardware"
    )
    chunks = _profile_chunks(payload)
    chunks.append(_chunk(case["note"], case["note_source"], 2))
    directive = runtime_disclosure_directive(case["question"], chunks)
    prompt = build_prompt(case["question"], chunks)

    assert SHORT_RUNTIME_LINE in directive
    assert "only the fallback when the numbered blocks do not cover the question" in directive
    assert "Do not volunteer hardware" in directive
    assert "Answer from the hardware facts" not in directive
    for fact in payload["required_profile_facts"]:
        assert fact not in directive
    assert case["note_source"] in prompt
    assert "docs/acrs" not in prompt
    assert "128 GB" not in prompt


def test_machine_question_without_the_profile_does_not_invent_specs():
    payload = _fixture()
    case = next(
        item for item in payload["cases"] if item["id"] == "machine-question-without-profile"
    )
    chunks = [_chunk(case["note"], case["note_source"])]
    directive = runtime_disclosure_directive(case["question"], chunks)

    assert SHORT_RUNTIME_LINE in directive
    assert "Do not invent specifications" in directive
    assert "Answer from the hardware facts" not in directive
    for fact in payload["required_profile_facts"]:
        assert fact not in directive
    assert "docs/acrs" not in directive
    assert case["note_source"] not in directive


def test_notes_that_answer_are_not_replaced_by_the_short_line():
    payload = _fixture()
    case = next(item for item in payload["cases"] if item["id"] == "notes-that-answer-are-used")
    chunks = [_chunk(case["note"], case["note_source"])]
    directive = runtime_disclosure_directive(case["question"], chunks)
    prompt = build_prompt(case["question"], chunks)

    assert case["note"] in prompt
    assert case["note_source"] in prompt
    assert "If the numbered blocks cover the question, answer from them" in directive
    assert "only the fallback when the numbered blocks do not cover the question" in directive
    assert "Answer from the hardware facts" not in directive
    for fact in payload["required_profile_facts"]:
        assert fact not in prompt


def test_service_question_does_not_become_a_hardware_question():
    payload = _fixture()
    question = "What runs at api.atlas-systems.uk?"
    directive = runtime_disclosure_directive(question, _profile_chunks(payload))
    assert SHORT_RUNTIME_LINE in directive
    assert "Answer from the hardware facts" not in directive
    assert "AMD Ryzen 9 9950X3D" not in directive


@pytest.mark.asyncio
async def test_stream_prompt_carries_profile_hardware_for_a_machine_question(monkeypatch):
    payload = _fixture()
    chunks = _profile_chunks(payload)

    async def fake_retrieve(http, settings, question, top_k):
        assert question == "what are you running on?"
        return chunks

    monkeypatch.setattr("app.streaming.retrieve", fake_retrieve)

    class FakeChatResponse:
        status_code = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def aiter_lines(self):
            yield json.dumps(
                {"message": {"content": "Answered from the retrieved note."}, "done": True}
            )

        async def aread(self):
            return b""

    class FakeHttp:
        def __init__(self):
            self.payload = None

        def stream(self, method, url, json, timeout, headers=None):  # noqa: A002
            self.payload = {"method": method, "url": url, "json": json, "timeout": timeout}
            return FakeChatResponse()

    from app.config import Settings
    from app.streaming import AskStreamRequest, _stream_answer

    http = FakeHttp()
    body = AskStreamRequest(question="what are you running on?")
    settings = Settings(llm_provider="ollama")
    async for _chunk in _stream_answer(http, settings, object(), body):
        pass

    messages = http.payload["json"]["messages"]
    system = messages[0]["content"]
    user = messages[-1]["content"]
    assert "only the fallback when the numbered blocks do not cover the question" in system
    assert "Answer from the hardware facts" in user
    assert payload["profile_source"] in user
    assert "docs/acrs" not in user
    for fact in payload["required_profile_facts"]:
        assert fact in user
    runtime_note = user.split("Runtime note:", 1)[1]
    assert SHORT_RUNTIME_LINE not in runtime_note
