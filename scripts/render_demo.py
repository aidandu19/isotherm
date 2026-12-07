"""Render terminal screenshots (SVG) for the README from real offline runs.

    ISOTHERM_HOME=/tmp/iso python scripts/render_demo.py
"""
import os
import pathlib

from rich.console import Console

from isotherm import cli

os.environ["ISOTHERM_NO_SPINNER"] = "1"
OUT = pathlib.Path(__file__).resolve().parents[1] / "docs" / "img"
OUT.mkdir(parents=True, exist_ok=True)


def shot(name, fn, *a, **k):
    cli.console = Console(record=True, width=118, force_terminal=True)
    fn(*a, **k)
    cli.console.save_svg(str(OUT / f"{name}.svg"), title=f"isotherm {name}")
    print("wrote", name)


shot("ask", cli.ask, "How much worse is the +2C hit in El Nino years than La Nina years, and what's the tail risk?",
     backend="offline", engine="native", approve=False, chaos=False, llm_critic=False, max_revisions=2, max_cost=0.5, as_json=False, quiet=False)
shot("trace", cli.trace, None)
shot("chaos", cli.ask, "Which assets are most exposed at +2C?", backend="offline", engine="langgraph", approve=False, chaos=True, llm_critic=False,
     max_revisions=2, max_cost=0.5, as_json=False, quiet=False)
shot("eval", cli.eval_, suite="all", backend="offline", engine="native", fail_under=0.0)
shot("graph", cli.graph, mermaid=False)
