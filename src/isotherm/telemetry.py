"""OpenTelemetry tracing for every run.

Spans follow the OpenTelemetry GenAI semantic conventions where they exist
(gen_ai.request.model, gen_ai.usage.input_tokens, gen_ai.tool.name ...). Every
run writes its spans as JSON lines to ~/.isotherm/runs/<run_id>/spans.jsonl so
`isotherm trace` can draw the waterfall offline. If OTEL_EXPORTER_OTLP_ENDPOINT
is set and the otlp extra is installed, spans also go to that collector
(Jaeger, Honeycomb, Grafana Tempo, Langfuse ...).
"""
from __future__ import annotations

import json
import os
import pathlib
import threading
from contextlib import contextmanager
from typing import Any, Iterator, Sequence

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult

from . import __version__


def home() -> pathlib.Path:
    return pathlib.Path(os.environ.get("ISOTHERM_HOME", pathlib.Path.home() / ".isotherm"))


def runs_dir() -> pathlib.Path:
    d = home() / "runs"
    d.mkdir(parents=True, exist_ok=True)
    return d


class JsonlRunExporter(SpanExporter):
    """Writes each finished span to the spans.jsonl of the run it belongs to."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sinks: dict[int, pathlib.Path] = {}

    def bind(self, trace_id: int, path: pathlib.Path) -> None:
        self._sinks[trace_id] = path

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        with self._lock:
            for s in spans:
                path = self._sinks.get(s.context.trace_id)
                if path is None:
                    continue
                rec = {
                    "name": s.name,
                    "span_id": f"{s.context.span_id:016x}",
                    "parent_id": f"{s.parent.span_id:016x}" if s.parent else None,
                    "start_ns": s.start_time,
                    "end_ns": s.end_time,
                    "status": s.status.status_code.name,
                    "attrs": dict(s.attributes or {}),
                    "events": [{"name": e.name, "attrs": dict(e.attributes or {})} for e in s.events],
                }
                with path.open("a") as f:
                    f.write(json.dumps(rec, default=str) + "\n")
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:  # pragma: no cover
        pass


_provider: TracerProvider | None = None
_exporter = JsonlRunExporter()


def tracer() -> trace.Tracer:
    global _provider
    if _provider is None:
        _provider = TracerProvider(resource=Resource.create({"service.name": "isotherm", "service.version": __version__}))
        _provider.add_span_processor(SimpleSpanProcessor(_exporter))
        if os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
            try:
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
                from opentelemetry.sdk.trace.export import BatchSpanProcessor

                _provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
            except ImportError:
                pass
    return _provider.get_tracer("isotherm")


@contextmanager
def run_span(run_id: str, question: str) -> Iterator[trace.Span]:
    d = runs_dir() / run_id
    d.mkdir(parents=True, exist_ok=True)
    with tracer().start_as_current_span("isotherm.run") as sp:
        _exporter.bind(sp.get_span_context().trace_id, d / "spans.jsonl")
        sp.set_attribute("isotherm.run_id", run_id)
        sp.set_attribute("isotherm.question", question[:500])
        yield sp


@contextmanager
def span(name: str, **attrs: Any) -> Iterator[trace.Span]:
    with tracer().start_as_current_span(name) as sp:
        for k, v in attrs.items():
            if v is not None:
                sp.set_attribute(k, v if isinstance(v, (str, int, float, bool)) else json.dumps(v, default=str))
        yield sp


def load_spans(run_id: str) -> list[dict]:
    p = runs_dir() / run_id / "spans.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def latest_run() -> str | None:
    runs = sorted((p for p in runs_dir().iterdir() if (p / "run.json").exists()), key=lambda p: p.stat().st_mtime)
    return runs[-1].name if runs else None
