"""A safe calculator, so derived numbers land in the ledger too.

The model must never do arithmetic in its head: if an answer needs a ratio or a
difference, it calls `calculate` and cites the result. Parsing is a whitelist
over Python's AST; no names, calls or attributes are evaluated.
"""
from __future__ import annotations

import ast
import operator as op

from pydantic import BaseModel, Field

from ..ledger import Fact
from .registry import ToolError, tool

_OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
        ast.Pow: op.pow, ast.USub: op.neg, ast.UAdd: op.pos}


def safe_eval(expr: str, env: dict[str, float]) -> float:
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.Name):
            if n.id not in env:
                raise ToolError(f"unknown variable '{n.id}'")
            return float(env[n.id])
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            if isinstance(n.op, ast.Pow) and abs(ev(n.right)) > 10:
                raise ToolError("exponent too large")
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ToolError(f"unsupported expression element: {type(n).__name__}")

    if len(expr) > 200:
        raise ToolError("expression too long")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise ToolError(f"cannot parse expression: {e.msg}") from None
    try:
        return ev(tree)
    except ZeroDivisionError:
        raise ToolError("division by zero") from None


class Var(BaseModel):
    name: str = Field(description="Variable name used in the expression.")
    value: float = Field(description="Its value, copied from a cited ledger fact.")


class CalcArgs(BaseModel):
    expression: str = Field(description="Arithmetic over the named variables, e.g. '(a - b) / b * 100'.")
    variables: list[Var] = Field(default_factory=list)
    label: str = Field(description="What the result means, e.g. 'El Nino loss vs all-years, % worse'.")
    unit: str = Field("x", description="musd, pct, years, degC, count or x.")


@tool("calculate", "math", CalcArgs)
def calculate(a: CalcArgs):
    """Evaluate arithmetic over numbers taken from earlier tool results, so derived figures (differences, ratios, % changes) are recorded and can be cited. Never compute numbers in prose; use this."""
    env = {v.name: v.value for v in a.variables}
    out = safe_eval(a.expression, env)
    return {"expression": a.expression, "variables": env, "result": out}, [Fact("result", out, a.unit, a.label)]
