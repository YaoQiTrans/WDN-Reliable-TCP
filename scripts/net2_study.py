"""Enumerate the optimal two-sensor layouts on Net2."""
from itertools import combinations_with_replacement
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reliablewdn.scoring import from_readings
from scripts.placement_experiments import save


def two_sensor_optima(sites, drops, tolerance):
    layouts = []
    for i, j in combinations_with_replacement(range(len(sites)), 2):
        score = from_readings(drops[:, [i, j]], p=.10, rho=.90, delta=tolerance)
        layouts.append({"sites": [sites[i], sites[j]], **score})

    optima = {}
    for model, objective in (("BPC", "pairs"), ("M1", "m1"), ("M2", "m2")):
        candidates = layouts
        if model == "BPC":
            candidates = [row for row in layouts if row["sites"][0] != row["sites"][1]]
        best = max(row[objective] for row in candidates)
        optima[model] = [row for row in candidates if row[objective] == best]
    return optima


def main():
    with np.load(ROOT / "data/signatures/net2.npz") as signatures:
        sites = signatures["sites"].tolist()
        drops = signatures["drops"]
    tolerance = .10
    optima = two_sensor_optima(sites, drops, tolerance)
    target = ROOT / "results/net2.json"
    save(target, {"net2_two_gauge_optima": optima})
    print(f"Saved Net2 layouts to {target}")


if __name__ == "__main__":
    main()
