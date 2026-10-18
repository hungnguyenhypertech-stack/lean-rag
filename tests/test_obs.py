from __future__ import annotations

import json
import logging

import pytest

from app.obs import JsonFormatter, request_id_var, trace_stage


def test_trace_stage_emits_structured_event(caplog):
    token = request_id_var.set("rid-1")
    try:
        with caplog.at_level(logging.INFO, logger="trace"):
            with trace_stage("search", input_count=1) as t:
                t.output_count = 5
                t.set_scores([0.1, 0.9, 0.5, 0.7])
    finally:
        request_id_var.reset(token)
    rec = caplog.records[-1]
    assert rec.fields["stage"] == "search"
    assert rec.fields["output_count"] == 5
    assert rec.fields["top_scores"] == [0.9, 0.7, 0.5]
    assert rec.fields["latency_ms"] >= 0


def test_trace_stage_records_errors(caplog):
    with caplog.at_level(logging.INFO, logger="trace"), pytest.raises(ValueError):
        with trace_stage("rerank"):
            raise ValueError("x")
    assert caplog.records[-1].fields["error"] == "ValueError"


def test_json_formatter_includes_request_id():
    token = request_id_var.set("rid-2")
    try:
        rec = logging.LogRecord("trace", logging.INFO, __file__, 1, "stage", None, None)
        rec.fields = {"stage": "x"}
        out = json.loads(JsonFormatter().format(rec))
    finally:
        request_id_var.reset(token)
    assert out["request_id"] == "rid-2" and out["stage"] == "x"


def test_log_buffer_filters_and_tails():
    from app.obs import LogBuffer

    buf = LogBuffer(capacity=5)
    lg = logging.getLogger("test.buffer")
    lg.propagate = False
    lg.addHandler(buf)
    lg.setLevel(logging.DEBUG)
    try:
        token = request_id_var.set("rid-A")
        lg.info("ingest start", extra={"fields": {"document_id": "doc-1"}})
        request_id_var.reset(token)
        lg.warning("slow provider")
        lg.error("boom")
        for i in range(4):
            lg.info("tick %d", i)
    finally:
        lg.removeHandler(buf)
    assert len(buf.records) == 5 and buf.seq == 7  # ring buffer keeps the newest 5
    assert [r["msg"] for r in buf.query(level="WARNING")] == ["boom"]
    assert [r["seq"] for r in buf.query(after=5)] == [6, 7]
    assert buf.query(q="TICK 3")[0]["msg"] == "tick 3"
    assert buf.query(logger="other") == []


def test_log_buffer_keeps_request_id_and_fields():
    from app.obs import LogBuffer

    buf = LogBuffer()
    lg = logging.getLogger("test.buffer2")
    lg.propagate = False
    lg.addHandler(buf)
    lg.setLevel(logging.INFO)
    token = request_id_var.set("rid-B")
    try:
        lg.info("stage", extra={"fields": {"stage": "chat.search", "obj": object()}})
    finally:
        request_id_var.reset(token)
        lg.removeHandler(buf)
    (rec,) = buf.query(request_id="rid-B")
    assert rec["stage"] == "chat.search" and isinstance(rec["obj"], str)  # non-JSON values stringified
