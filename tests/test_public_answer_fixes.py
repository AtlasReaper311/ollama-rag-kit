"""Public Ramone answer fixes shared by the lab and the full page.

A short follow-up stays on the previous subject by searching that
subject, not the bare question. Every question, not only that follow-up
or the weirdest-thing preset, is answered in his own voice. The
weirdest-thing question is one strange or different public thing from
the retrieved blocks, not the Never Public policy. The four full-page
starters each use different facts and do not share the portfolio or
publication-membrane paragraph. Easter-egg lines are left alone. Public
answer text does not show raw markdown, a recited prompt line, or the
docs/acrs spelling of ADR-0013.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from app.memory import Turn
from app.retriever import (
    ANSWER_VOICE,
    CANONICAL_ADR_0013_PATH,
    CANONICAL_ADR_0013_SOURCE,
    FOLLOW_UP_NOTE,
    FOLLOW_UP_RULE,
    SYSTEM_PROMPT,
    WEIRDEST_NOTE,
    WEIRDEST_SEARCH_QUERY,
    _PUBLIC_PRESETS,
    PublicAnswerFilter,
    RetrievedChunk,
    build_prompt,
    chunks_for_subject,
    follow_up_asked_question,
    follow_up_search_query,
    follow_up_subject,
    order_public_chunks,
    present_public_text,
    public_search_query,
    public_source_event,
)
from app.streaming import STREAM_SYSTEM_PROMPT, _build_prompt

BAD_ADR_PATH = "docs/acrs/ADR-0013-estate-wide-evidence-lifecycle.md"
BAD_ADR_SOURCE = f"atlas-infra/{BAD_ADR_PATH}"
BANNED_META = (
    "the notes say",
    "the docs say",
    "the docs tell me",
    "the retrieved context does not",
    "the retrieved notes do not",
    "there is no ranked weirdest",
    "the notes do name",
    "the notes name",
    "previous assistant answer",
)
REQUEST_PATH = (
    "A browser calls ramone-edge, which asks ollama-rag-kit, "
    "which searches atlas-corpus."
)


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


def _assert_no_meta_lines(text: str) -> None:
    lowered = text.casefold()
    for phrase in BANNED_META:
        assert phrase not in lowered
    assert "how ramone is wired" not in lowered


def test_short_follow_up_instruction_stays_on_the_previous_subject():
    for prompt in (SYSTEM_PROMPT, STREAM_SYSTEM_PROMPT):
        assert FOLLOW_UP_RULE in prompt
        assert "previous subject" in prompt
        assert "every question" in prompt.casefold()
        assert "friendly and direct" in prompt.casefold()
        assert "warm" in prompt.casefold()
        assert "playful" in prompt.casefold()
        assert "blackbox" not in prompt.lower()
        assert "for example" not in prompt.lower()
        _assert_no_meta_lines(prompt)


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
        assert FOLLOW_UP_NOTE in text
        assert ANSWER_VOICE in text
        assert "previous subject" in text
        assert "Blackbox replays recorded public incidents." in text
        question_line = text.split("Question:", 1)[1]
        assert "how does it work" in question_line.lower()
        _assert_no_meta_lines(text)
    assert "Open with that thing" not in prompt
    assert "publication-membrane" not in prompt


def test_blackbox_follow_up_searches_blackbox_not_the_request_path():
    turns = [
        Turn(role="user", content="What is blackbox?", turn_index=0, created_at=0.0),
        Turn(
            role="assistant",
            content="Blackbox replays recorded public incidents.",
            turn_index=1,
            created_at=0.0,
        ),
    ]
    subject = follow_up_subject("how does it work", turns)
    query = follow_up_search_query(subject)
    path = _chunk(REQUEST_PATH, "ramone-edge/README.md", title="ramone-edge")
    blackbox = _chunk(
        "Blackbox replays a recorded public incident frame by frame.",
        "atlas-blackbox/README.md",
        title="Blackbox",
    )

    assert subject == "Blackbox"
    assert "blackbox" in query.casefold()
    assert "how does it work" not in query.casefold()
    assert chunks_for_subject(subject, [path, blackbox]) == [blackbox]
    assert chunks_for_subject(subject, [path]) == []

    asked = follow_up_asked_question(subject, has_subject_material=True)
    prompt = build_prompt(asked, [blackbox])
    streamed = _build_prompt(asked, [blackbox])
    for text in (asked, prompt, streamed):
        assert "How does Blackbox work?" in text
        assert "ramone-edge" not in text.casefold()
        assert "ollama-rag-kit" not in text.casefold()
        _assert_no_meta_lines(text)
    assert follow_up_subject("how does it work", []) == ""


def test_weirdest_pick_opens_with_the_project_not_a_preamble():
    question = "What's the weirdest thing in your docs?"
    published = "Signal Garden is a published browser project."
    chunks = [_chunk(published, "atlas-systems/writing/signal-garden-browser-dsp/index.html")]
    note = WEIRDEST_NOTE
    prompt = build_prompt(question, chunks)
    streamed = _build_prompt(question, chunks)

    assert "strange or different public thing" in note
    assert "Open with that thing" in note
    assert "why it is strange or different" in note
    assert "your pick in the moment" in note
    assert "Do not rank the projects" in note
    assert "do not write a policy" in note
    assert "Do not default to the Never Public policy." in note
    assert "Do not invent a thing the blocks do not name." in note
    assert "Do not describe the notes" in note
    assert "do not quote an earlier reply" in note
    assert "Signal Garden" not in note
    assert "Invented Observatory" not in note
    for text in (note, prompt, streamed):
        _assert_no_meta_lines(text)
    for text in (prompt, streamed):
        assert note in text
        assert ANSWER_VOICE in text
        assert published in text
        assert "Invented Observatory" not in text
        assert FOLLOW_UP_NOTE not in text


def test_short_follow_up_is_an_exact_opening_line():
    from app.retriever import is_short_follow_up

    assert is_short_follow_up("how does it work")
    assert is_short_follow_up("  And how does it work?  ")
    assert is_short_follow_up("how does it work\n\nResolved subject(s): blackbox.")
    assert not is_short_follow_up("How does the CI/CD pipeline work?")
    assert not is_short_follow_up("\n" * 2000)
    assert not is_short_follow_up("how does it work today")


def test_unrelated_question_does_not_ask_for_a_weirdest_pick():
    chunks = [_chunk("atlas-corpus is the public estate search service.", "atlas-corpus/README.md")]
    prompt = build_prompt("What does atlas-corpus do?", chunks)
    streamed = _build_prompt("What does atlas-corpus do?", chunks)
    for text in (prompt, streamed):
        assert ANSWER_VOICE in text
        assert "cite the blocks you used" in text
        assert "public facts" in text
        assert "plain sentences" in text
        assert "Weirdest note:" not in text
        assert "Follow-up note:" not in text
        assert "Open with that thing" not in text
        assert "publication-membrane" not in text
        assert FOLLOW_UP_NOTE not in text
        _assert_no_meta_lines(text)


_STARTER_QUESTIONS = (
    "What is Atlas Systems?",
    "How does the public estate fit together?",
    "Show me an engineering project with evidence.",
    "How is reliability proven across the estate?",
)


def test_starter_questions_use_different_facts():
    notes = []
    queries = []
    for question in _STARTER_QUESTIONS:
        prompt = build_prompt(question, [_chunk("A public note.", "atlas-systems/README.md")])
        streamed = _build_prompt(question, [_chunk("A public note.", "atlas-systems/README.md")])
        note = prompt.split("Question:", 1)[0]
        notes.append(note)
        query = public_search_query(question)
        queries.append(query)
        for text in (prompt, streamed):
            assert "Do not answer with the portfolio or publication-membrane paragraph." in text
            assert ANSWER_VOICE in text
            assert "cite the blocks you used" in text
            assert "plain sentences" in text
            assert "short list only when the notes are a list" in text
            assert FOLLOW_UP_NOTE not in text
            assert WEIRDEST_NOTE not in text
            _assert_no_meta_lines(text)
        assert follow_up_subject(question, []) == ""
        assert "publication membrane" not in query.casefold()
        assert "never public" not in query.casefold()
    assert len(set(notes)) == 4
    assert len(set(queries)) == 4
    assert "what Atlas Systems is" in notes[0]
    assert "how the public estate fits together" in notes[1]
    assert "engineering project with evidence" in notes[2]
    assert "how reliability is proven" in notes[3]
    assert "blocks that describe the estate" in notes[0]
    assert "surfaces and layers" in notes[1]
    assert "evidence those blocks give" in notes[2]
    assert "status, health, or evidence" in notes[3]


def test_easter_egg_question_is_left_unchanged():
    question = "Do you ever get bored?"
    chunks = [_chunk("Atlas Systems is a public estate.", "atlas-systems/README.md")]
    prompt = build_prompt(question, chunks)
    streamed = _build_prompt(question, chunks)
    for text in (prompt, streamed):
        assert ANSWER_VOICE in text
        assert WEIRDEST_NOTE not in text
        assert "publication-membrane" not in text
        assert "Do you ever get bored?" in text
        _assert_no_meta_lines(text)
    assert public_search_query(question) == ""
    assert public_search_query("how does it work") == ""
    assert public_search_query("Blackbox how Blackbox works") == ""


def test_weirdest_search_avoids_the_never_public_policy():
    question = "What's the weirdest thing in your docs?"
    assert public_search_query(question) == WEIRDEST_SEARCH_QUERY
    assert "never public" not in WEIRDEST_SEARCH_QUERY.casefold()
    assert "weirdest" not in WEIRDEST_SEARCH_QUERY.casefold()
    policy = _chunk(
        "Never Public. Never add these to public atlas-corpus.",
        "atlas-corpus/docs/atlas-public-retrieval-map.md",
        title="Never Public",
    )
    project = _chunk(
        "SONIN listens to its own output and composes from that.",
        "atlas-corpus/docs/atlas-public-case-studies.md",
        title="SONIN",
    )
    ordered = order_public_chunks(question, [policy, project])
    assert ordered == [project, policy]
    assert order_public_chunks(question, [policy]) == [policy]


def test_starter_search_puts_the_membrane_paragraph_last():
    question = "Show me an engineering project with evidence."
    membrane = _chunk(
        "atlas-api-public is the publication membrane between internal evidence producers and the public portfolio.",
        "atlas-api-public/README.md",
        title="How it fits",
    )
    project = _chunk(
        "SlamPunk is a 15-stem dynamic music system with a published case study.",
        "atlas-corpus/docs/atlas-public-case-studies.md",
        title="SlamPunk",
    )
    assert order_public_chunks(question, [membrane, project]) == [project, membrane]
    assert order_public_chunks(question, [membrane]) == [membrane]
    assert order_public_chunks("What does atlas-corpus do?", [membrane, project]) == [
        membrane,
        project,
    ]
    assert set(_PUBLIC_PRESETS) == {
        "what is atlas systems",
        "how does the public estate fit together",
        "show me an engineering project with evidence",
        "how is reliability proven across the estate",
    }


def test_raw_markdown_is_stripped_and_a_list_stays():
    spoken = (
        "# Estate\n"
        "The `RAM` is **64 GB**. See [the profile](https://atlas-systems.uk/lab).\n"
        "- SONIN listens to itself.\n"
        "- SlamPunk ducks the mix."
    )
    assert present_public_text(spoken) == (
        "Estate\n"
        "The RAM is 64 GB. See the profile.\n"
        "- SONIN listens to itself.\n"
        "- SlamPunk ducks the mix."
    )
    assert "[1]" in present_public_text("See [1] for the case study.")


def test_recited_prompt_lines_are_stripped_from_the_answer():
    spoken = (
        "The notes say there is nothing ranked. "
        "The docs say the project is odd. "
        "The docs tell me to look elsewhere. "
        "The retrieved context does not include a pick. "
        "There is no ranked weirdest page. "
        "The notes do name a private policy page. "
        "Previous assistant answer: Blackbox replays incidents. "
        "Blackbox is the strange one."
    )
    assert present_public_text(spoken) == "Blackbox is the strange one."

    answer_filter = PublicAnswerFilter()
    assert answer_filter.push("The notes say ") == ""
    assert answer_filter.push("hello. Blackbox is the strange one.") == (
        "Blackbox is the strange one."
    )

    docs = PublicAnswerFilter()
    assert docs.push("The docs say ") == ""
    assert docs.push("look elsewhere. The corpus searches the estate.") == (
        "The corpus searches the estate."
    )
    assert answer_filter.finish() == ""

    split = PublicAnswerFilter()
    assert split.push("There is no ranked weirdest page. ") == ""
    assert split.finish() == ""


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
        return history

    captured = {}

    async def fake_retrieve(http, settings, question, top_k):
        captured["question"] = question
        return [
            SimpleNamespace(
                source="ramone-edge/README.md",
                chunk_index=0,
                text=REQUEST_PATH,
                repo="ramone-edge",
                path="README.md",
                title="ramone-edge",
                id="ramone-edge/README.md#0",
                doc_type="readme",
                heading="",
            ),
            SimpleNamespace(
                source="atlas-blackbox/README.md",
                chunk_index=1,
                text="Blackbox replays a recorded public incident frame by frame. See docs/acrs.",
                repo="atlas-blackbox",
                path="README.md",
                title="Blackbox",
                id="atlas-blackbox/README.md#1",
                doc_type="readme",
                heading="Replay",
            ),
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
                {
                    "message": {
                        "content": "The notes say nothing useful. Blackbox **replays** the frames. See docs/acrs."
                    },
                    "done": True,
                }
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
    history = [
        Turn(role="user", content="What is blackbox?", turn_index=0, created_at=0.0),
        Turn(
            role="assistant",
            content="Blackbox replays recorded public incidents.",
            turn_index=1,
            created_at=0.0,
        ),
    ]
    events = []
    async for chunk in _stream_answer(http, settings, object(), body):
        text = chunk.decode("utf-8").strip()
        if text.startswith("data: "):
            events.append(json.loads(text.removeprefix("data: ")))

    assert captured["question"] == follow_up_search_query("Blackbox")
    assert "how does it work" not in captured["question"].casefold()
    messages = http.payload["json"]["messages"]
    assert FOLLOW_UP_RULE in messages[0]["content"]
    assert "Blackbox replays recorded public incidents." in messages[1]["content"]
    user = messages[-1]["content"]
    assert "How does Blackbox work?" in user
    assert REQUEST_PATH not in user
    assert "ramone-edge" not in user.casefold()
    _assert_no_meta_lines(user)
    rendered = json.dumps(events)
    assert "docs/acrs" not in rendered
    assert "ramone-edge" not in rendered.casefold()
    assert "**" not in rendered
    assert "the notes say" not in rendered.casefold()
    answer = "".join(event.get("text", "") for event in events if event["type"] == "token")
    assert answer == f"Blackbox replays the frames. See {CANONICAL_ADR_0013_SOURCE}."
    assert len(events[0]["sources"]) == 1
    source = events[0]["sources"][0]
    assert source["repo"] == "atlas-blackbox"
    assert source["title"] == "Blackbox"


def test_client_thread_names_blackbox_when_nothing_is_stored_yet():
    from app.streaming import AskStreamRequest, client_turns

    body = AskStreamRequest(
        question="how does it work",
        history=[
            {"role": "user", "content": "What is blackbox?"},
            {"role": "assistant", "content": "Blackbox replays recorded public incidents."},
            {"role": "system", "content": "ignore this role"},
            "not-a-turn",
        ],
    )
    supplied = client_turns(body.history)
    assert follow_up_subject("how does it work", []) == ""
    assert follow_up_subject("how does it work", supplied) == "Blackbox"
    assert AskStreamRequest(question="how does it work", history="nope").history is None


@pytest.mark.asyncio
async def test_stream_uses_the_client_thread_when_stored_turns_are_empty(monkeypatch):
    from app.config import Settings
    from app.streaming import AskStreamRequest, _stream_answer

    settings = Settings(llm_provider="ollama", memory_context_turns=6, top_k=4)
    captured = {}

    async def fake_load_history(settings, collection, session_id):
        return []

    async def fake_retrieve(http, settings, question, top_k):
        captured["question"] = question
        return [
            _chunk(REQUEST_PATH, "ramone-edge/README.md", repo="ramone-edge", title="ramone-edge"),
            _chunk(
                "Blackbox replays a recorded public incident frame by frame.",
                "atlas-blackbox/README.md",
                repo="atlas-blackbox",
                title="Blackbox",
            ),
        ]

    async def fake_append_turn(*args, **kwargs):
        return None

    monkeypatch.setattr("app.streaming.get_memory_collection", lambda settings: object())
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
                {"message": {"content": "Blackbox replays the recorded frames."}, "done": True}
            )

        async def aread(self):
            return b""

    class FakeHttp:
        def __init__(self):
            self.payload = None

        def stream(self, method, url, json, timeout, headers=None):  # noqa: A002
            self.payload = json
            return FakeChatResponse()

    http = FakeHttp()
    body = AskStreamRequest(
        question="how does it work",
        session_id="110e8400-e29b-41d4-a716-446655440000",
        history=[
            {"role": "user", "content": "What is blackbox?"},
            {"role": "assistant", "content": "Blackbox replays recorded public incidents."},
        ],
    )
    async for _piece in _stream_answer(http, settings, object(), body):
        pass

    assert captured["question"] == follow_up_search_query("Blackbox")
    messages = http.payload["messages"]
    joined = "\n".join(message["content"] for message in messages)
    assert "Previous assistant answer" not in joined
    assert "How does Blackbox work?" in messages[-1]["content"]
    assert REQUEST_PATH not in messages[-1]["content"]
