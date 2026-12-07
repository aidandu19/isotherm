"""Re-derive golden expected numbers straight from the snapshot, without the tool code."""
import json
from importlib import resources

import numpy as np
import yaml


def load(name):
    return json.loads(resources.files("isotherm.data").joinpath(f"{name}.json").read_text())


def nav_mean(enso, w):
    p = load("physical")
    s = p["scenarios"][enso][w]
    return sum(np.mean(s["assets"][a["id"]]["m"]) * a["value_musd"] for a in p["assets"])


def golden():
    return {g["id"]: g for g in yaml.safe_load(resources.files("isotherm.suites").joinpath("golden.yaml").read_text())}


def test_nav_expectations():
    g = golden()
    assert abs(nav_mean("all", "2") - g["nav_plus2_all"]["numbers"][0]["value"]) < 0.06
    assert abs(nav_mean("all", "1") - g["nav_plus1_all"]["numbers"][0]["value"]) < 0.06
    assert abs(nav_mean("super_nino", "2") - g["super_nino"]["numbers"][0]["value"]) < 0.06
    nino, nina = nav_mean("nino", "2"), nav_mean("nina", "2")
    assert abs((nino - nina) / nina * 100 - g["enso_compare"]["numbers"][2]["value"]) < 0.06


def test_heat_expectations():
    ex = load("physical")["extremes"]
    assert ex["DC02"]["rp_of_today50"][1:] == [7.5, 1.7]
    assert ex["DC01"]["rp_of_today50"][2] == 2.1
