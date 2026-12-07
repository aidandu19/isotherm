"""The evidence ledger.

Every tool call writes one entry. Each entry carries the raw result plus a flat
list of *facts*: named numbers with units. The writer must cite entries as [E3],
and the critic checks every number in the answer against the facts of the
entries it cites. If a number cannot be found there (within tolerance, allowing
for the usual rounding and unit changes), the claim is unsupported.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Fact:
    key: str
    value: float
    unit: str  # "musd", "pct", "years", "year", "degC", "count", "score", "x"
    label: str


@dataclass
class Entry:
    id: str
    tool: str
    args: dict[str, Any]
    data: dict[str, Any]
    facts: list[Fact]
    step_id: str | None = None

    def brief(self, max_facts: int = 40) -> str:
        """Compact text the model sees: the facts, never raw tool prose."""
        lines = [f"[{self.id}] {self.tool}({_fmt_args(self.args)})"]
        for f in self.facts[:max_facts]:
            lines.append(f"  - {f.label}: {_fmt(f.value, f.unit)}")
        if len(self.facts) > max_facts:
            lines.append(f"  - ... {len(self.facts) - max_facts} more facts")
        return "\n".join(lines)


def _fmt_args(a: dict) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in a.items())


def _fmt(v: float, unit: str) -> str:
    if unit == "musd":
        return f"{'-' if v < 0 else ''}${abs(v):,.1f}m"
    if unit == "pct":
        return f"{v:.2f}%"
    if unit == "degC":
        return f"{v:.1f}C"
    if unit == "years":
        return f"{v:.1f} years"
    if unit == "year":
        return f"{v:.0f}"
    if unit == "count":
        return f"{v:,.0f}"
    return f"{v:,.3g}"


@dataclass
class Ledger:
    entries: dict[str, Entry] = field(default_factory=dict)

    def add(self, tool: str, args: dict, data: dict, facts: list[Fact], step_id: str | None = None) -> Entry:
        eid = f"E{len(self.entries) + 1}"
        e = Entry(eid, tool, args, data, facts, step_id)
        self.entries[eid] = e
        return e

    def get(self, eid: str) -> Entry | None:
        return self.entries.get(eid)

    def all_facts(self) -> list[tuple[str, Fact]]:
        return [(e.id, f) for e in self.entries.values() for f in e.facts]

    def brief(self) -> str:
        return "\n\n".join(e.brief() for e in self.entries.values())
