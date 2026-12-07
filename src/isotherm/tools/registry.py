"""Typed tool registry.

A tool is a plain function with a pydantic input model. The registry turns the
model into a strict JSON schema for Claude, validates arguments before any call
(model-made or planner-made), and writes every result to the evidence ledger.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from functools import cache
from importlib import resources
from typing import Any, Callable

from pydantic import BaseModel, ValidationError

from ..ledger import Entry, Fact, Ledger


class ToolError(Exception):
    """Raised for bad arguments or a failed call; the message goes back to the model."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_model: type[BaseModel]
    fn: Callable[[BaseModel], tuple[dict, list[Fact]]]
    domain: str  # physical | transition | capital | math

    def schema(self) -> dict:
        s = self.input_model.model_json_schema()
        s.pop("title", None)
        _strictify(s)
        return {"name": self.name, "description": self.description, "input_schema": s, "strict": True}


def _strictify(s: dict) -> None:
    """Make a pydantic schema acceptable for strict tool use."""
    if s.get("type") == "object":
        s["additionalProperties"] = False
        props = s.get("properties", {})
        s["required"] = list(props)
        for p in props.values():
            p.pop("title", None)
            p.pop("default", None)
            _strictify(p)
    for k in ("$defs", "definitions"):
        for d in s.get(k, {}).values():
            d.pop("title", None)
            _strictify(d)
    for k in ("anyOf", "allOf"):
        for d in s.get(k, []):
            _strictify(d)
    if "items" in s and isinstance(s["items"], dict):
        _strictify(s["items"])


REGISTRY: dict[str, Tool] = {}


def tool(name: str, domain: str, input_model: type[BaseModel]):
    def deco(fn):
        REGISTRY[name] = Tool(name, (fn.__doc__ or "").strip(), input_model, fn, domain)
        return fn

    return deco


@cache
def dataset(name: str) -> dict:
    return json.loads(resources.files("isotherm.data").joinpath(f"{name}.json").read_text())


def validate(name: str, args: dict[str, Any]) -> BaseModel:
    if name not in REGISTRY:
        raise ToolError(f"unknown tool '{name}'. Known tools: {', '.join(sorted(REGISTRY))}")
    try:
        return REGISTRY[name].input_model.model_validate(args)
    except ValidationError as e:
        msgs = "; ".join(f"{'.'.join(map(str, x['loc'])) or 'args'}: {x['msg']}" for x in e.errors())
        raise ToolError(f"invalid arguments for {name}: {msgs}") from None


def call(name: str, args: dict[str, Any], ledger: Ledger, step_id: str | None = None) -> tuple[Entry, float]:
    parsed = validate(name, args)
    t0 = time.perf_counter()
    data, facts = REGISTRY[name].fn(parsed)
    dt = time.perf_counter() - t0
    clean = parsed.model_dump(mode="json", exclude_none=True)
    return ledger.add(name, clean, data, facts, step_id), dt


def schemas() -> list[dict]:
    return [t.schema() for t in REGISTRY.values()]
