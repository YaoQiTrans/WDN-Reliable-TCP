"""Compare optimal two-sensor layouts and find a minimum pair cover on Net2."""
from itertools import combinations, combinations_with_replacement
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reliablewdn.audit import from_readings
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


def minimum_pair_cover(sites, drops, tolerance):
    first, second = np.triu_indices(len(drops), k=1)
    coverage = np.abs(drops[first] - drops[second]) > tolerance
    coverage = coverage[coverage.any(axis=1)]

    # If only one site distinguishes a pair, every full cover must include it.
    forced = np.flatnonzero(coverage[coverage.sum(axis=1) == 1].any(axis=0)).tolist()
    remaining = coverage[~coverage[:, forced].any(axis=1)]
    candidates = np.flatnonzero(remaining.any(axis=0)).tolist()
    for count in range(len(candidates) + 1):
        for extra in combinations(candidates, count):
            if remaining[:, list(extra)].any(axis=1).all():
                selected = [sites[i] for i in sorted(forced + list(extra))]
                return len(coverage), selected
    raise RuntimeError("No cover found for the distinguishable burst pairs")


def main():
    with np.load(ROOT / "data/signatures/net2.npz") as signatures:
        sites = signatures["sites"].tolist()
        drops = signatures["drops"]
    tolerance = .10
    optima = two_sensor_optima(sites, drops, tolerance)
    pairs, cover = minimum_pair_cover(sites, drops, tolerance)
    target = ROOT / "results/net2.json"
    save(target, {
        "net2_two_gauge_optima": optima,
        "net2_full_cover_pairs": pairs,
        "net2_full_cover_minimum": len(cover),
        "net2_full_cover_sites": cover,
    })
    print(f"Saved Net2 layouts to {target}")


if __name__ == "__main__":
    main()
