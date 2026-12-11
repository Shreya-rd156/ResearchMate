"""Smoke tests for the Streamlit UI shell.

AppTest runs app.py without a browser and reports any exception raised while
the page is being built. These tests protect the layout from later changes.
"""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"

TABS = ["Chat", "Summarisation", "Paper Comparison", "Research Gap Analysis"]

PAPERS = [
    {
        "paper_name": "attention.pdf",
        "title": "Attention Is All You Need",
        "page_count": 15,
        "chunk_count": 62,
        "file_hash": "a1b2c3d4e5f6",
    },
    {
        "paper_name": "bert.pdf",
        "title": "BERT: Pre-training of Deep Bidirectional Transformers",
        "page_count": 16,
        "chunk_count": 71,
        "file_hash": "f6e5d4c3b2a1",
    },
]

MESSAGES = [
    {"role": "user", "content": "What is the main objective?"},
    {
        "role": "assistant",
        "content": "The main objective is ... [attention.pdf, p.2]",
        "citations": [{"paper_name": "attention.pdf", "page_number": 2}],
        "sources": [
            {
                "paper_name": "attention.pdf",
                "page_number": 2,
                "section": "Introduction",
                "snippet": "The goal of this paper is ...",
            }
        ],
    },
]


def _run(papers=None, messages=None) -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    if papers is not None:
        at.session_state["papers"] = papers
    if messages is not None:
        at.session_state["messages"] = messages
    return at.run()


def test_empty_library_shell_renders():
    at = _run()
    assert not at.exception
    assert [tab.label for tab in at.tabs] == TABS
    assert len(at.file_uploader) == 2
    assert any(button.label == "＋ New Chat" for button in at.button)
    assert at.chat_input[0].disabled is True


def test_library_and_chat_shell_render_with_papers():
    at = _run(PAPERS, MESSAGES)
    assert not at.exception
    assert len(at.chat_message) == 2
    assert sum(1 for button in at.button if button.label == "Remove") == 2
    assert at.chat_input[0].disabled is False
    assert any(button.label == "Download chat" for button in at.get("download_button"))


def test_suggested_questions_appear_before_first_message():
    at = _run(PAPERS, [])
    assert not at.exception
    labels = [button.label for button in at.button]
    assert "What is the main objective?" in labels
    assert "Explain the methodology" in labels


def test_remove_button_drops_one_paper():
    at = _run(PAPERS, [])
    removed_hash = PAPERS[0]["file_hash"]
    remove = next(button for button in at.button if button.label == "Remove")

    at = remove.click().run()

    assert not at.exception
    remaining = at.session_state["papers"]
    assert len(remaining) == 1
    assert removed_hash not in {paper["file_hash"] for paper in remaining}


def test_upload_notices_render_and_keep_the_state_key():
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.session_state["upload_notices"] = [("success", "Added sample.pdf")]

    at = at.run()

    assert not at.exception
    assert [element.value for element in at.success] == ["Added sample.pdf"]
    assert at.session_state["upload_notices"] == []


def test_chat_stays_locked_until_papers_are_indexed():
    not_indexed = [{**PAPERS[0], "chunk_count": 0}]

    at = _run(not_indexed, [])

    assert not at.exception
    assert at.chat_input[0].disabled is True
    labels = [button.label for button in at.button]
    assert "What is the main objective?" not in labels
