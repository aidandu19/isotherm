"""Build the data snapshot isotherm ships with, from the three source projects.

    python scripts/build_snapshot.py \
        --emulator ../climate-emulator-stress \
        --bonds ../green-bond-checker \
        --radar ../fund-diligence-screener

Nothing here is modelled or estimated: it copies and reshapes outputs those
projects already produced, so every number the agent quotes can be traced back
to a file in a public repo.
"""
from __future__ import annotations

import argparse
import json
import pathlib

OUT = pathlib.Path(__file__).resolve().parents[1] / "src" / "isotherm" / "data"
FX_EUR_USD = 1.10  # same fixed rate fund-diligence-screener/radar/build.py uses


def physical(root: pathlib.Path) -> dict:
    res = json.loads((root / "site" / "data" / "results.json").read_text())
    scen = {}
    for enso, by_w in res["scen"].items():
        scen[enso] = {}
        for w in ("1", "2"):
            s = by_w[w]
            scen[enso][w] = {
                "years": s["years"],
                "assets": {
                    a["id"]: {
                        "m": a["m"],
                        "drivers": a["drivers"],
                        "h0": a["h0"],
                        "h1": a["h1"],
                    }
                    for a in s["assets"]
                },
            }
    return {
        "source": "github.com/aidandu19/climate-emulator-stress site/data/results.json",
        "model": res["meta"]["model"],
        "assets": res["assets"],
        "params": res["params"],
        "enso_years": res["enso"],
        "scenarios": scen,
        "extremes": res["extremes"],
    }


def bonds(root: pathlib.Path) -> dict:
    reports = json.loads((root / "data" / "allocation" / "reports.json").read_text())
    return {
        "source": "github.com/aidandu19/green-bond-checker data/allocation/reports.json",
        "reports": reports,
    }


def radar(root: pathlib.Path) -> dict:
    c = json.loads((root / "data" / "radar" / "commitments.json").read_text())
    for r in c["rows"]:
        v = r["amount_native_m"]
        r["usd_m"] = round(v * FX_EUR_USD, 2) if r["currency"] == "EUR" else v
    return {
        "source": "github.com/aidandu19/fund-diligence-screener data/radar/commitments.json",
        "fx_eur_usd": FX_EUR_USD,
        **c,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emulator", type=pathlib.Path, required=True)
    ap.add_argument("--bonds", type=pathlib.Path, required=True)
    ap.add_argument("--radar", type=pathlib.Path, required=True)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in (
        ("physical.json", physical(a.emulator)),
        ("bonds.json", bonds(a.bonds)),
        ("capital.json", radar(a.radar)),
    ):
        (OUT / name).write_text(json.dumps(data, separators=(",", ":")))
        print(f"wrote {name}: {(OUT / name).stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
