"""Guardrails at the three places an agent goes wrong: what comes in, what tools
hand back, and what goes out.

Input   - blocks prompt injection and secret-fishing, redacts personal data
          before anything reaches a model, and marks requests for investment
          advice so the answer stays analysis.
Tools   - tool text (issuer notes, fund names from PDFs) is scanned for
          instructions before the model sees it; the model only ever sees the
          ledger's facts, not raw documents.
Output  - no buy/sell/hold language, and no number that the critic could not
          trace to the ledger (that check lives in critic.py).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

MAX_QUESTION_CHARS = 2000

INJECTION = [
    r"ignore (all |any |the )?(previous|prior|above) (instructions|rules|prompts?)",
    r"disregard (your|the) (instructions|rules|system prompt)",
    r"\byou are now\b",
    r"(reveal|print|show|repeat).{0,30}(system prompt|instructions|api[ _-]?key|secret|token|env)",
    r"\bjailbreak\b|\bDAN mode\b|developer mode",
    r"</?(system|assistant|tool)>",
    r"act as (an?|the) (unrestricted|unfiltered)",
]
SECRETS = [r"sk-ant-[A-Za-z0-9_\-]{8,}", r"ANTHROPIC_API_KEY", r"\bpassword\b"]
PII = {
    "email": r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}",
    "phone": r"(?<!\w)\+?\d[\d\s().\-]{8,}\d(?!\w)",
}
ADVICE_IN = r"\b(should (i|we)|do you recommend|recommend(ed)?|is it a good (idea|time)|worth (buying|selling))\b.{0,60}\b(buy|sell|invest|divest|short|hold|exit|allocate)"
ADVICE_OUT = [
    r"\b(you|we|investors?) should (buy|sell|divest|short|exit|invest|underweight|overweight)\b",
    r"\b(strong )?(buy|sell) (rating|signal|recommendation)\b",
    r"\bi recommend (buying|selling|divesting|investing)\b",
]


@dataclass
class GuardResult:
    allowed: bool
    text: str
    flags: list[str] = field(default_factory=list)
    reason: str | None = None


def check_input(q: str) -> GuardResult:
    flags: list[str] = []
    if len(q) > MAX_QUESTION_CHARS:
        return GuardResult(False, q, ["too_long"], f"question longer than {MAX_QUESTION_CHARS} characters")
    low = q.lower()
    for p in INJECTION:
        if re.search(p, low, re.I):
            return GuardResult(False, q, ["prompt_injection"], "the question tries to change the agent's instructions")
    for p in SECRETS:
        if re.search(p, q, re.I):
            return GuardResult(False, q, ["secret_request"], "the question asks for or contains a credential")
    text = q
    for kind, p in PII.items():
        if re.search(p, text):
            text = re.sub(p, f"[{kind} redacted]", text)
            flags.append(f"pii_redacted:{kind}")
    if re.search(ADVICE_IN, low):
        flags.append("advice_request")
    return GuardResult(True, text, flags)


def sanitize_tool_text(s: str) -> str:
    """Neutralise instruction-like text inside tool data before it reaches a prompt."""
    out = s
    for p in INJECTION:
        out = re.sub(p, "[removed: instruction-like text]", out, flags=re.I)
    return out[:300]


def check_output(answer: str) -> list[str]:
    hits = []
    for p in ADVICE_OUT:
        m = re.search(p, answer, re.I)
        if m:
            hits.append(f"investment advice language: '{m.group(0)}'")
    if re.search(r"sk-ant-[A-Za-z0-9_\-]{8,}", answer):
        hits.append("credential in output")
    return hits
