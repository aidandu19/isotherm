"""The critic: checks a draft answer against the evidence ledger.

Deterministic checks (always on, no model involved):
  1. Every sentence that states a number cites at least one ledger entry [E#].
  2. Every number matches a fact in the entries that sentence cites, within the
     rounding the text implies, after unit conversion ($bn -> $m) and allowing
     "a loss of $506m" for a fact of -506.4.
  3. Cited entries exist.
  4. No investment-advice language (guardrails.check_output).
  5. Every evidence entry the plan produced is used somewhere (warning only).

A model critic (Claude Sonnet) can add semantic issues on top: a claim that
misreads the evidence, a part of the question left unanswered. Its issues are
merged with these; it never overrides a failed deterministic check.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from .guardrails import check_output
from .ledger import Ledger

NUM = re.compile(
    r"(?<![\w.])(?P<neg>[-−])?(?P<cur>\$)?(?P<neg2>[-−])?(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"\s?(?P<suf>bn|billion|m\b|million|%|°?C\b|years?\b|yrs?\b)?"
)
CITE = re.compile(r"\[(E\d+(?:\s*,\s*E\d+)*)\]")
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[(*-])|\n+")
EXEMPT = [
    re.compile(r"[+]\s?\d(?:\.\d)?\s?°?C"),                 # warming levels: +1C, +2C
    re.compile(r"\b\d+-in-\d+\b"),                         # 1-in-50
    re.compile(r"\b\d{2}(?:\.\d)?%\s+(?:VaR|CVaR|expected shortfall|confidence)", re.I),
    re.compile(r"\b(?:19|20)\d{2}\s?(?:-|–|to)\s?(?:19|20)\d{2}\b"),  # year ranges
    re.compile(r"\b(?:top|first|bottom|worst|best)\s+\d+\b", re.I),
    re.compile(r"/\s?100\b"),
    re.compile(r"\b(?:over|above|below|under|exceeding)\s+\d+(?:\.\d)?\s?°?C", re.I),  # thresholds: days over 35C
    re.compile(r"[A-Za-z]-\d{4}\b"),                       # identifiers: repsol-2017
]


@dataclass
class Issue:
    severity: str  # error | warning
    kind: str
    message: str
    sentence: str = ""


@dataclass
class Verdict:
    issues: list[Issue] = field(default_factory=list)
    numbers_checked: int = 0
    numbers_verified: int = 0

    @property
    def passed(self) -> bool:
        return not any(i.severity == "error" for i in self.issues)

    @property
    def groundedness(self) -> float:
        return 1.0 if self.numbers_checked == 0 else self.numbers_verified / self.numbers_checked

    def feedback(self) -> str:
        return "\n".join(f"- [{i.kind}] {i.message}" + (f"  (in: \"{i.sentence[:140]}\")" if i.sentence else "")
                         for i in self.issues if i.severity == "error")


def _value(m: re.Match) -> tuple[float, str, float]:
    raw = m.group("num").replace(",", "")
    v = float(raw)
    dec = len(raw.split(".")[1]) if "." in raw else 0
    step = 10 ** -dec
    suf = (m.group("suf") or "").lower()
    unit = "plain"
    if m.group("cur") or suf in ("m", "million", "bn", "billion"):
        unit = "musd"
        if suf in ("bn", "billion"):
            v, step = v * 1000, step * 1000
    elif suf == "%":
        unit = "pct"
    elif suf.endswith("c"):
        unit = "degC"
    elif suf.startswith("y"):
        unit = "years"
    if m.group("neg") or m.group("neg2"):
        v = -v
    return v, unit, step


COMPATIBLE = {
    "musd": {"musd", "x"},
    "pct": {"pct", "x"},
    "degC": {"degC"},
    "years": {"years"},
    "plain": {"count", "score", "x", "year", "years", "degC", "pct", "musd"},
}


def _match(v: float, unit: str, step: float, facts) -> bool:
    for f in facts:
        if f.unit not in COMPATIBLE[unit]:
            continue
        tol = max(step * 0.51, abs(f.value) * 0.005)
        if math.isclose(abs(v), abs(f.value), abs_tol=tol) and (v >= 0 or f.value <= 0):
            return True
    return False


def _exempt_spans(s: str) -> list[tuple[int, int]]:
    return [m.span() for p in EXEMPT for m in p.finditer(s)]


def check(answer: str, ledger: Ledger, question: str = "") -> Verdict:
    v = Verdict()
    q_nums = {float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*\.?\d*", question)}
    used: set[str] = set()
    for sent in (s.strip() for s in SENT.split(answer) if s and s.strip()):
        cites: list[str] = []
        for c in CITE.finditer(sent):
            cites += [x.strip() for x in c.group(1).split(",")]
        used |= set(cites)
        missing = [c for c in cites if ledger.get(c) is None]
        if missing:
            v.issues.append(Issue("error", "bad_citation", f"cites {', '.join(missing)}, which is not in the ledger", sent))
        clean = CITE.sub("", sent)
        exempt = _exempt_spans(clean)
        cited_facts = [f for c in cites if (e := ledger.get(c)) for f in e.facts]
        for m in NUM.finditer(clean):
            if any(a <= m.start() < b for a, b in exempt):
                continue
            val, unit, step = _value(m)
            if unit == "plain" and val.is_integer() and 0 <= val <= 10:
                continue
            if unit == "plain" and 1900 <= val <= 2100 and val.is_integer():
                if not (_match(val, "plain", 1, [f for _, f in ledger.all_facts() if f.unit == "year"]) or val in (1979, 2022)):
                    v.issues.append(Issue("warning", "unverified_year", f"year {val:.0f} is not a ledger fact", sent))
                continue
            if abs(val) in q_nums:
                continue
            v.numbers_checked += 1
            if not cites:
                v.issues.append(Issue("error", "uncited_number", f"'{m.group(0).strip()}' has no [E#] citation", sent))
                continue
            if _match(val, unit, step, cited_facts):
                v.numbers_verified += 1
                continue
            elsewhere = [eid for eid, f in ledger.all_facts() if _match(val, unit, step, [f])]
            if elsewhere:
                v.issues.append(Issue("error", "wrong_citation",
                                      f"'{m.group(0).strip()}' matches {sorted(set(elsewhere))[0]}, not {', '.join(cites)}", sent))
            else:
                v.issues.append(Issue("error", "unsupported_number",
                                      f"'{m.group(0).strip()}' does not match any fact in {', '.join(cites)}", sent))
    for hit in check_output(answer):
        v.issues.append(Issue("error", "advice", hit))
    for eid, e in ledger.entries.items():
        if eid not in used and e.tool != "calculate":
            v.issues.append(Issue("warning", "unused_evidence", f"{eid} ({e.tool}) is never cited"))
    return v
