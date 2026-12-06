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
from reliablewdn.problem import bits, load_problem, marginal_count, with_site_capacities
from reliablewdn.optimize import solve_master, solve_direct
from reliablewdn.pair_cover import solve_pair_cover
from reliablewdn.unrestricted import maximal_sites
from reliablewdn.audit import from_readings
from scripts.sensitivity_settings import RELIABILITY_SETTINGS

OUT = ROOT / "results" / "placement"
SETTINGS = [(.02,.90),(.05,.90),(.10,.90),(.15,.90),(.10,.85),(.10,.89),
            (.10,.95),(.10,.985),(.10,.99)]
LIMIT = 3600
BENCHMARK_CASES = [
    (3, 5, .90), (3, 8, .90), (3, 12, .90), (5, 5, .90),
    (12, 5, .90), (17, 5, .90), (3, 5, .985), (5, 5, .985),
]


def path(network, method, budget=5, p=.1, rho=.9, count=0, memory_gb=6):
    suffix = f"_mem{memory_gb:g}" if method=="direct" and memory_gb!=6 else ""
    return OUT / f"{network}_n{count}_b{budget}_p{p:g}_r{rho:g}_{method}{suffix}.json"


def read(*args, **kwargs):
    return json.loads(path(*args, **kwargs).read_text())


def benchmark_path(number, method, budget, rho):
    memory_gb = 18 if (number, method, budget, rho) == (12, "direct", 5, .90) else 6
    return path(f"ky{number}", method, budget, .1, rho, memory_gb=memory_gb)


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


def settings(number, group):
    if group == "main":
        return [(m,5,.10,.90) for m in ("m1","certified")]
    if group == "curves":
        return [(m,b,.1,.9) for b in range(9) for m in ("m1","certified")] + [
            (m,5,p,r) for p,r in RELIABILITY_SETTINGS for m in ("m1","certified")]
    if group == "timing":
        return [(m,5,.1,r) for r in (.9,.985) for m in ("m1","certified","cuts","direct")]
    if group in ("large-cuts","large-direct"):
        return [(group.split("-")[1],5,.1,.90)]
    if group == "scale":
        budgets = (5,8,12) if number == 3 else (5,)
        return [(m,b,.1,r) for b in budgets for r in ((.9,.985) if b==5 else (.9,))
                for m in ("certified","cuts","direct")]
    raise ValueError(group)


def run(number, group, direct_memory=6):
    network = f"ky{number}"
    if group == "bpc":
        target=path(network,"bpc")
        if not target.exists():
            with np.load(ROOT/"data/signatures"/(network+".npz")) as archive:
                values=archive["drops"]
                junctions=archive["sites"].tolist()
            solve=solve_pair_cover(values,5,.10,LIMIT)
            ids=list(bits(solve["layout"])) if solve["layout"] is not None else []
            score=from_readings(values[:,ids],.1,.9,.1) if ids else None
            if score is not None:
                assert score["pairs"]==solve["objective"]
            save(target,dict(network=network,method="bpc",budget=5,p=.1,rho=.9,candidates=len(junctions),
                             sites=[junctions[j] for j in ids],score=score,solver=solve,limit=LIMIT,threads=1))
            print(network,"BPC",solve["status"],solve["objective"],flush=True)
        return
    count = 18 if group == "timing" else 0
    tasks = [task for task in dict.fromkeys(settings(number,group))
             if not path(network,*task,count,direct_memory).exists()]
    if not tasks:
        return
    start = perf_counter()
    physical = load_problem(network,count,.10)
    reduced = maximal_sites(physical)
    prep = perf_counter() - start
    with np.load(ROOT / "data/signatures" / (network+".npz")) as archive:
        names = {s:i for i,s in enumerate(archive["sites"])}
        values = archive["drops"]
    expanded = {}
    print(network, group, "candidate junctions", physical.m, "maximal columns",reduced.m,flush=True)
    for method,b,p,r in tasks:
        target=path(network,method,b,p,r,count,direct_memory)
        if target.exists():
            continue
        # M1 uses at most q copies per junction in its coverage rows. Extra slots
        # only pad a full-budget layout when too few representative junctions remain.
        cap = max(1,b)
        if method == "m1":
            cap = max((b+reduced.m-1)//reduced.m, min(cap, marginal_count(p,r)))
        if cap not in expanded:
            expanded[cap] = with_site_capacities(reduced,[cap]*reduced.m)
        problem = expanded[cap]
        if method == "direct":
            log_file = str(target.with_suffix(".log")) if direct_memory != 6 else None
            solve = solve_direct(problem,b,p,r,LIMIT,direct_memory,log_file)
        else:
            solve = solve_master(problem,b,p,r,method,LIMIT)
        selected = [problem.sites[i] for i in bits(solve["layout"])] if solve["layout"] is not None else None
        score = None
        if selected is not None:
            score = from_readings(values[:,[names[s] for s in selected]],p,r,.10)
            objective = score["m1" if method=="m1" else "m2"]
            assert objective >= solve["objective"] and (solve["status"]!="optimal" or objective==solve["objective"])
            assert solve["bound"] is None or objective <= solve["bound"] + 1e-5
        save(target, dict(network=network,method=method,budget=b,p=p,rho=r,
             candidates=physical.m,representatives=reduced.m,eligible=len(problem.eligible),site_capacity=b,
             internal_copies=cap,threads=1,limit=LIMIT,soft_memory_gb=direct_memory if method=="direct" else 6,
             preprocess_seconds=prep,solver=solve,sites=selected,score=score))
        print(network,method,b,p,r,solve["status"],solve["objective"],round(solve["elapsed"],2),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("group",choices=["bpc","main","curves","timing","scale","large-cuts","large-direct"])
    parser.add_argument("networks",type=int,nargs="+")
    parser.add_argument("--direct-memory", type=float, nargs="+", default=[6])
    args=parser.parse_args()
    for net in args.networks:
        for memory_gb in args.direct_memory:
            run(net,args.group,memory_gb)
