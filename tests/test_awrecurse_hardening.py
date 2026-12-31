"""Hardening, CLI ergonomics, and awdecide integration tests for awrecurse."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from awrecurse import RecurseClient, RecurseError, RecursionEngine, recurse_body
from awrecurse.cli import main as cli_main
from awrecurse.ranker import DecideRanker


def test_engine_rejects_non_positive_or_bool_chunk_size_and_iterations():
    for bad in (0, -1, -100, True, False):
        with pytest.raises(ValueError, match="chunk_size"):
            RecursionEngine(chunk_size=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_iterations"):
            RecursionEngine(max_iterations=bad)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="chunk_size"):
        recurse_body("ctx", "q", chunk_size=True)  # type: ignore[arg-type]


def test_engine_rejects_empty_query_and_records_examined_trace():
    eng = RecursionEngine(lambda p: "NOT_FOUND", chunk_size=10, max_iterations=2)
    r_empty = eng.recurse("some text", "   ")
    assert r_empty.success is False
    assert r_empty.error == "Query is empty"
    assert r_empty.iterations == 0

    r = eng.recurse("a" * 30, "find needle")
    assert r.success is False
    assert r.slices_read == []
    d = r.to_dict()
    assert d["trace"]["total_chunks"] == 3
    assert d["trace"]["slices_examined"] == [(0, 10), (10, 20)]


def test_client_non_json_and_non_object_raise_recurse_error():
    class _RawTransport(httpx.BaseTransport):
        def __init__(self, body: bytes):
            self.body = body

        def handle_request(self, request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=self.body)

    c_html = RecurseClient("http://test.invalid")
    c_html._http = lambda: httpx.Client(
        transport=_RawTransport(b"<html>err</html>"), base_url=c_html.base_url
    )
    with pytest.raises(RecurseError, match="invalid JSON"):
        c_html.health()

    c_list = RecurseClient("http://test.invalid")
    c_list._http = lambda: httpx.Client(
        transport=_RawTransport(b"[1, 2]"), base_url=c_list.base_url
    )
    with pytest.raises(RecurseError, match="expected JSON object"):
        c_list.health()


def test_ranker_rejects_non_finite_confidence_and_degrades_to_doc_order():
    chunks = [(0, "alpha"), (5, "beta")]
    ranker = DecideRanker(
        post=lambda path, body: {
            "answers": [
                {
                    "decision_id": "d0",
                    "answer": "yes",
                    "confidence": float("nan"),
                    "source": "engine",
                },
                {"decision_id": "d1", "answer": "yes", "confidence": 0.5, "source": "engine"},
            ]
        }
    )
    assert ranker.rank("find alpha", chunks) == chunks
    assert ranker.last_error and "document order" in ranker.last_error


def test_ranker_from_awdecide_loop_in_process_and_via_client():
    awdecide = pytest.importorskip("awdecide")
    loop = awdecide.Loop(awdecide.Ladder([]), awdecide.Ledger(Path(":memory:")))

    # Build 10 sections with the needle in the last section (section 9)
    sections = []
    for i in range(10):
        head = "Section 9. Secret code ALPHA-99. " if i == 9 else f"Section {i}. Weather report. "
        sections.append((head + "pad " * 40)[:200].ljust(200))
    doc = "".join(sections)

    # Pre-teach the loop that the needle slice fingerprint answers "yes"
    from awrecurse.ranker import query_shape, slice_fingerprint

    q = "What is the secret code?"
    state = f"q:{query_shape(q)}|s:{slice_fingerprint(sections[9])}"
    loop.teach("decide.awrecurse.slice", state, "yes", correct=True, kind="bool")

    ranker = DecideRanker.from_loop(loop)
    client = RecurseClient(
        complete_fn=lambda p: "ALPHA-99" if "ALPHA-99" in p else "NOT_FOUND",
        ranker=ranker,
    )
    res = client.recurse(doc, q, chunk_size=200, max_iterations=2)
    assert res["success"] is True
    assert res["final_answer"] == "ALPHA-99"
    assert ranker.last_error is None


def test_cli_flags_after_subcommand_positional_fallback_and_errors(tmp_path, monkeypatch, capsys):
    doc = tmp_path / "doc.txt"
    doc.write_text("hello world", encoding="utf-8")

    fake_client = RecurseClient(complete_fn=lambda p: "42")
    monkeypatch.setattr("awrecurse.cli._client", lambda args: fake_client)

    # README form: flags AFTER ask
    rc = cli_main(["ask", "--file", str(doc), "--query", "what?", "--chunk-size", "100", "--json"])
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["final_answer"] == "42"

    # awsh form: positional <file> <query>
    rc_pos = cli_main(["ask", str(doc), "what?", "--chunk-size", "100", "--json"])
    assert rc_pos == 0
    assert json.loads(capsys.readouterr().out)["final_answer"] == "42"

    # Directory passed as --file exits 2 cleanly (never IsADirectoryError)
    rc_dir = cli_main(["ask", "--file", str(tmp_path), "--query", "what?"])
    assert rc_dir == 2
    assert "file not found" in capsys.readouterr().err


def test_cli_complete_flag_refuses_cleanly_with_exit_2(capsys):
    with pytest.raises(SystemExit) as exc:
        cli_main(["--complete", "foo:bar", "health"])
    assert exc.value.code == 2
    assert "--complete" in capsys.readouterr().err
