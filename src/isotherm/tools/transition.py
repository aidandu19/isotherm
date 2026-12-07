"""Green bond tools over green-bond-checker allocation reports.

The transparency score uses the same fixed rules as green-bond-checker's
checker/spend.py: points for what a careful investor needs to see in an
allocation report. Flags say what the report shows. None of them is a finding
that a bond is greenwashing.
"""
from __future__ import annotations

import datetime as dt
import re
from typing import Literal

from pydantic import BaseModel, Field

from ..ledger import Fact
from .registry import ToolError, dataset, tool

AS_OF = dt.date(2026, 12, 7)  # date the reports were read
STALE_MONTHS = 18
POINTS = [
    ("amounts", 20, "Amounts given for every spending category"),
    ("unallocated", 10, "Unallocated balance stated"),
    ("refinancing", 15, "Refinancing share stated"),
    ("impact", 15, "Impact measured in numbers"),
    ("assurance", 15, "Named external check on allocation"),
    ("fresh", 10, f"Report less than {STALE_MONTHS} months old"),
    ("projects", 15, "Spend traceable to projects, not pools or budget lines"),
]


def _months_old(s: str | None) -> int | None:
    if not s:
        return None
    m = re.match(r"(\d{4})-(\d{2})", s)
    if not m:
        y = re.search(r"(\d{4})", s)
        return None if not y else (AS_OF.year - int(y.group(1))) * 12 + AS_OF.month - 12
    return (AS_OF.year - int(m.group(1))) * 12 + AS_OF.month - int(m.group(2))


def score(r: dict) -> dict:
    if r.get("missing"):
        return {"total": 0, "earned": {}, "flags": ["No allocation report found"], "age": None}
    cats = r.get("categories") or []
    tags = set(r.get("tags") or [])
    a = r.get("assurance") or {}
    age = _months_old(r.get("as_of"))
    ok = {
        "amounts": bool(cats) and all(c.get("amount") is not None for c in cats),
        "unallocated": r.get("unallocated") is not None,
        "refinancing": r.get("refinancing_pct") is not None,
        "impact": bool(r.get("impact")),
        "assurance": bool(a.get("provider")) and a.get("scope") in ("allocation", "both"),
        "fresh": age is not None and age <= STALE_MONTHS,
        "projects": not (tags & {"portfolio_pool", "budget_lines", "no_project_detail"}),
    }
    earned = {k: (w if ok[k] else 0) for k, w, _ in POINTS}
    return {"total": sum(earned.values()), "earned": earned, "flags": list(r.get("flags") or []), "age": age}


def _reports() -> list[dict]:
    return dataset("bonds")["reports"]


def _find(issuer: str) -> dict:
    q = issuer.strip().lower().replace(" ", "-")
    for r in _reports():
        if r["id"] == q or r["id"].startswith(q) or q in r["id"]:
            return r
    names = ", ".join(r["id"] for r in _reports())
    raise ToolError(f"no allocation report for '{issuer}'. Covered: {names}")


class BondArgs(BaseModel):
    issuer: str = Field(description="Issuer name or id, e.g. 'orsted', 'repsol-2017', 'germany'.")


@tool("bond_transparency", "transition", BondArgs)
def bond_transparency(a: BondArgs):
    """How well one green bond issuer's latest allocation report shows where the money went: transparency score out of 100 (fixed rules), refinancing share, largest spending category, external assurance, report age and red flags."""
    r = _find(a.issuer)
    sc = score(r)
    facts = [Fact("score", sc["total"], "score", f"{r['id']} transparency score /100")]
    if r.get("missing"):
        return {"id": r["id"], "missing": True, "note": r.get("note")}, facts
    if r.get("refinancing_pct") is not None:
        facts.append(Fact("refinancing_pct", r["refinancing_pct"], "pct", "share refinancing past spend"))
    cats = sorted(r.get("categories") or [], key=lambda c: -(c.get("pct") or 0))
    if cats and cats[0].get("pct") is not None:
        facts.append(Fact("top_category_pct", cats[0]["pct"], "pct", f"largest category: {cats[0]['name']}"))
    if r.get("allocated") is not None:
        facts.append(Fact("allocated", r["allocated"], "x", f"allocated, {r.get('currency')} m"))
    for i, fl in enumerate(sc["flags"]):
        for n, pct in re.findall(r"(\d+(?:\.\d+)?)\s?(%)?", fl):
            if not (1900 <= float(n) <= 2100):
                facts.append(Fact(f"flag{i}:{n}", float(n), "pct" if pct else "x", f"number quoted in flag {i + 1}"))
    if sc["age"] is not None:
        facts.append(Fact("age_months", sc["age"], "count", "report age in months"))
    data = {"id": r["id"], "title": r.get("title"), "as_of": r.get("as_of"), "assurance": r.get("assurance"),
            "earned": sc["earned"], "flags": sc["flags"], "categories": cats, "url": r.get("url")}
    return data, facts


class LeagueArgs(BaseModel):
    order: Literal["best", "worst"] = "worst"
    n: int = Field(5, ge=1, le=18)


@tool("bond_league", "transition", LeagueArgs)
def bond_league(a: LeagueArgs):
    """Rank the 18 covered green bond issuers by allocation-report transparency score. Returns the n best or worst, with each issuer's score and first flag."""
    rows = [{"id": r["id"], **score(r)} for r in _reports()]
    rows.sort(key=lambda x: (x["total"], x["id"]), reverse=a.order == "best")
    rows = rows[: a.n]
    facts = [Fact(f"{x['id']}:score", x["total"], "score", f"{x['id']} score /100") for x in rows]
    allscores = [score(r)["total"] for r in _reports()]
    facts.append(Fact("median_score", sorted(allscores)[len(allscores) // 2], "score", "median score of all 18"))
    return {"rows": [{"id": x["id"], "score": x["total"], "flag": (x["flags"] or [""])[0]} for x in rows]}, facts
