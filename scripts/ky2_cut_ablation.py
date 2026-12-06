"""Compare basic and greedily strengthened witness cuts on the KY 2 sensitivity runs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from unittest.mock import patch

import gurobipy as gp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from placement_experiments import LIMIT, OUT, save
from reliablewdn import optimize
from reliablewdn.audit import from_readings
from reliablewdn.problem import bits, load_problem, popcount, with_site_capacities
from reliablewdn.unrestricted import maximal_sites


def extended_cut(family, layout, p, rho, stats):
    threshold = 1 - rho
    chosen = optimize.failed_comparisons(family, layout, p, rho)
    useful = 0
    for row in chosen:
        useful |= row
    outside = useful & ~layout
    test = useful & layout
    for j in bits(outside):
        candidate = test | (1 << j)
        if optimize.failure(chosen, candidate, p) > threshold:
            test = candidate
    removed = outside & test
    if removed:
        stats["cuts_strengthened"] += 1
        stats["rhs_terms_removed"] += popcount(removed)
    return outside & ~test


def run(round_number):
    records = []
    for path in sorted(OUT.glob("ky2_n0_*_certified.json")):
        data = json.loads(path.read_text())
        if data["solver"].get("cut_submissions", 0):
            records.append(data)
    records.sort(key=lambda data: (data["rho"], data["p"]), reverse=True)
    target = OUT / f"ky2_cut_ablation_round{round_number}.json"
    if target.exists():
        raise FileExistsError(target)
    physical = load_problem("ky2", 0, .10)
    reduced = maximal_sites(physical)
    with np.load(ROOT / "data/signatures/ky2.npz") as archive:
        sites = {name: i for i, name in enumerate(archive["sites"])}
        readings = archive["drops"]
    report = dict(network="ky2", candidates=physical.m, representatives=reduced.m,
                  gurobi=list(gp.gurobi.version()), seed=0, threads=1, limit=LIMIT,
                  round=round_number, runs=[])
    direct_cut = optimize.make_cut
    for i, data in enumerate(records):
        budget, p, rho = data["budget"], data["p"], data["rho"]
        problem = with_site_capacities(reduced, [budget] * reduced.m)
        order = [True, False]
        if (i + round_number) % 2 == 0:
            order.reverse()
        for extend in order:
            stats = Counter()

            def make_cut(family, layout, p, rho):
                stats["cuts_constructed"] += 1
                if extend:
                    return extended_cut(family, layout, p, rho, stats)
                return direct_cut(family, layout, p, rho)

            print(f"Starting p={p} rho={rho} extend={extend}", flush=True)
            with patch.object(optimize, "make_cut", make_cut):
                result = optimize.solve_master(problem, budget, p, rho, "certified", LIMIT)
            selected = [sites[problem.sites[j]] for j in bits(result["layout"])]
            score = from_readings(readings[:, selected], p, rho, .10)["m2"]
            assert score == result["objective"] == result["bound"] == data["solver"]["objective"]
            assert result["status"] == "optimal"
            row = dict(budget=budget, p=p, rho=rho, extend=extend, audited_objective=score,
                       **{key: result[key] for key in ("status", "bound", "oracle_calls", "cut_submissions",
                               "nodes", "solver_seconds", "elapsed")},
                       cuts_constructed=stats["cuts_constructed"],
                       cuts_strengthened=stats["cuts_strengthened"],
                       rhs_terms_removed=stats["rhs_terms_removed"])
            report["runs"].append(row)
            save(target, report)
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, required=True, dest="round_number")
    run(parser.parse_args().round_number)
