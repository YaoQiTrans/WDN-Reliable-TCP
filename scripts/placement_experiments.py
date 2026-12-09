"""Solve the Kentucky designs with independent instruments and unrestricted co-location."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reliablewdn.problem import bits, load_problem
from reliablewdn.optimize import solve_master, solve_direct
from reliablewdn.pair_cover import solve_pair_cover_rows
from reliablewdn.unrestricted import maximal_sites
from reliablewdn.scoring import from_readings
from scripts.sensitivity_settings import RELIABILITY_SETTINGS

OUT = ROOT / "results" / "placement"
COUNTED_OUT = OUT / "site_counts"
REFERENCE_BUDGET = 20
LIMIT = 3600
BENCHMARK_BUDGET = 10
BENCHMARK_NETWORKS = range(1, 11)
BENCHMARK_METHODS = ("direct", "cuts", "certified")


def path(network, method, budget=REFERENCE_BUDGET, p=.1, rho=.9):
    suffix = "_mem12" if method == "direct" else ""
    directory = OUT if method == "bpc" else COUNTED_OUT
    return directory / f"{network}_n0_b{budget}_p{p:g}_r{rho:g}_{method}{suffix}.json"


def read(*args, **kwargs):
    return json.loads(path(*args, **kwargs).read_text())


def reference_layouts(number):
    """Only certified optima under all three criteria enter the layout comparison."""
    records = [read(f"ky{number}", method) for method in ("bpc", "m1", "certified")]
    return records if all(row["solver"]["status"] == "optimal" for row in records) else None


def benchmark_path(number, method, budget, rho):
    return path(f"ky{number}", method, budget, .1, rho)


def save(target, data):
    target.parent.mkdir(exist_ok=True, parents=True)
    payload = json.dumps(data, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile("w", encoding="utf8", dir=target.parent, prefix=target.stem+"-",
                            suffix=".tmp", delete=False) as stream:
        tmp = Path(stream.name)
        stream.write(payload)
    try:
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def budget_grid(reference_budget=REFERENCE_BUDGET):
    return sorted(set(range(2,31,2)) | {0,1,5,reference_budget})


def settings(number, group, reference_budget=REFERENCE_BUDGET):
    if group == "main":
        return [(m,reference_budget,.10,.90) for m in ("m1","certified")]
    if group == "curves":
        if number != 2:
            raise ValueError("The sensitivity analysis uses KY 2.")
        return [(m,b,.1,.9) for b in budget_grid(reference_budget) if b for m in ("m1","certified")] + [
            (m,reference_budget,p,r) for p,r in RELIABILITY_SETTINGS for m in ("m1","certified")]
    if group == "benchmark":
        if number not in BENCHMARK_NETWORKS:
            raise ValueError("The computational benchmark covers KY 1 through KY 10.")
        return [(method,BENCHMARK_BUDGET,.10,.90) for method in BENCHMARK_METHODS]
    raise ValueError(group)


def selected_sites(problem, solution):
    if "site_counts" in solution:
        counts = solution["site_counts"]
        return ([site for site,n in zip(problem.sites,counts) for _ in range(n)]
                if counts is not None else None)
    layout = solution["layout"]
    return [problem.sites[i] for i in bits(layout)] if layout is not None else None


def run(number, group, reference_budget=REFERENCE_BUDGET):
    network = f"ky{number}"
    if group == "bpc":
        target=path(network,"bpc",reference_budget)
        if not target.exists():
            with np.load(ROOT/"data/signatures"/(network+".npz")) as archive:
                values=archive["drops"]
                junctions=archive["sites"].tolist()
            solve=solve_pair_cover_rows(values,reference_budget,.10,LIMIT)
            ids=list(bits(solve["layout"])) if solve["layout"] is not None else []
            score=from_readings(values[:,ids],.1,.9,.1) if solve["layout"] is not None else None
            if score is not None:
                assert score["pairs"]==solve["objective"]
            save(target,dict(network=network,method="bpc",budget=reference_budget,p=.1,rho=.9,candidates=len(junctions),
                             sites=[junctions[j] for j in ids],score=score,solver=solve,limit=LIMIT,threads=1))
            print(network,"BPC",solve["status"],solve["objective"],flush=True)
        return
    tasks = [task for task in dict.fromkeys(settings(number, group, reference_budget))
             if not path(network, *task).exists()]
    if not tasks:
        return
    start = perf_counter()
    physical = load_problem(network, .10)
    reduced = maximal_sites(physical)
    prep = perf_counter() - start
    with np.load(ROOT / "data/signatures" / (network+".npz")) as archive:
        names = {s:i for i,s in enumerate(archive["sites"])}
        values = archive["drops"]
    print(network, group, "candidate junctions", physical.m, "maximal columns",reduced.m,flush=True)
    for method,b,p,r in tasks:
        target=path(network, method, b, p, r)
        if target.exists():
            continue
        cap = max(1,b)
        if method == "direct":
            target.parent.mkdir(exist_ok=True, parents=True)
            solve = solve_direct(reduced,b,p,r,LIMIT,12,str(target.with_suffix(".log")),site_capacity=cap)
        else:
            solve = solve_master(reduced,b,p,r,method,LIMIT,site_capacity=cap,memory_gb=12)
        selected = selected_sites(reduced,solve)
        score = None
        if selected is not None:
            assert len(selected) == b
            score = from_readings(values[:,[names[s] for s in selected]],p,r,.10)
            objective = score["m1" if method=="m1" else "m2"]
            assert objective >= solve["objective"] and (solve["status"]!="optimal" or objective==solve["objective"])
            assert solve["bound"] is None or objective <= solve["bound"] + 1e-5
        save(target, dict(network=network,method=method,budget=b,p=p,rho=r,
             candidates=physical.m,representatives=reduced.m,eligible=len(reduced.eligible),site_capacity=b,
             representation="ordered_instruments_at_sites" if method=="direct" else "site_counts",
             threads=1,limit=LIMIT,soft_memory_gb=12,
             preprocess_seconds=prep,solver=solve,sites=selected,score=score))
        print(network,method,b,p,r,solve["status"],solve["objective"],round(solve["elapsed"],2),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["main", "bpc", "curves", "benchmark"])
    parser.add_argument("networks", type=int, nargs="*", metavar="KY_NUMBER",
                        help="Kentucky network numbers (default: all networks in this experiment)")
    parser.add_argument("--budget", type=int, help="Reference sensor budget (default 20)")
    args = parser.parse_args()
    if not args.networks:
        args.networks = {"curves": [2], "benchmark": BENCHMARK_NETWORKS}.get(args.group, range(1, 19))
    if any(n not in range(1, 19) for n in args.networks):
        parser.error("Network numbers must be between 1 and 18.")
    if args.group == "curves" and set(args.networks) != {2}:
        parser.error("The sensitivity analysis uses KY 2.")
    if args.group == "benchmark" and any(n not in BENCHMARK_NETWORKS for n in args.networks):
        parser.error("The computational benchmark covers KY 1 through KY 10.")
    if args.budget is not None and (args.budget < 0 or args.group == "benchmark"):
        parser.error("--budget must be nonnegative and applies to main, bpc or curves.")
    for number in args.networks:
        run(number, args.group, REFERENCE_BUDGET if args.budget is None else args.budget)
