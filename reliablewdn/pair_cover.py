"""Maximize distinguished burst pairs by adding missed pair groups to a restricted MILP."""
from collections import Counter
from math import ceil
from time import perf_counter

import numpy as np


def _uncovered_patterns(drops, selected, delta):
    """Full physical-site distinction masks of all pairs missed by this layout."""
    missing = Counter()
    readings = np.ascontiguousarray(drops[:, selected])
    for j in range(1, len(drops)):
        missed = ~np.any(np.abs(readings[:j] - readings[j]) > delta, axis=1)
        if missed.any():
            masks = np.abs(drops[:j][missed] - drops[j]) > delta
            missing.update(map(bytes, np.packbits(masks, axis=1, bitorder="little")))
    return missing


def solve_pair_cover_rows(drops, budget, delta, limit, memory_gb=12):
    """Minimize missed pairs on a growing subset; every subset gives a global bound."""
    import gurobipy as gp
    from .optimize import solver_model
    from .problem import bits

    start = perf_counter()
    events, sites = drops.shape
    if not 0 <= budget <= sites:
        raise ValueError("The budget must be between zero and the number of sites")
    if budget == 0:
        return dict(status="optimal", objective=0, bound=0, layout=0, elapsed=0.0,
                    build_seconds=0.0, solver_seconds=0.0, gap=0.0, nodes=0)
    total = events * (events - 1) // 2
    sparse = Counter()
    covered_by_one = np.zeros(sites, dtype=np.int64)
    for j in range(1, events):
        masks = np.abs(drops[:j] - drops[j]) > delta
        covered_by_one += masks.sum(axis=0)
        small = masks.sum(axis=1) <= 12
        sparse.update(map(bytes, np.packbits(masks[small], axis=1, bitorder="little")))
    zero = bytes((sites + 7) // 8)
    unavoidable = sparse.pop(zero, 0)
    chosen = [int(covered_by_one.argmax())]
    missing = _uncovered_patterns(drops, chosen, delta)
    missing.pop(zero, None)
    while len(chosen) < budget:
        gains = np.zeros(sites, dtype=np.int64)
        keys = list(missing)
        for offset in range(0, len(keys), 1024):
            block = keys[offset:offset + 1024]
            packed = np.frombuffer(b"".join(block), dtype=np.uint8).reshape(len(block), -1)
            masks = np.unpackbits(packed, axis=1, count=sites, bitorder="little")
            weights = np.asarray([missing[key] for key in block], dtype=np.int64)
            gains += weights @ masks
        gains[chosen] = -1
        site = int(gains.argmax())
        chosen.append(site)
        byte, bit = divmod(site, 8)
        missing = {key: count for key, count in missing.items() if not key[byte] & (1 << bit)}
    best = list(chosen)
    incumbent = total - unavoidable - sum(missing.values())
    upper = total - unavoidable
    # Include every pattern missed by the greedy start with its full multiplicity.
    sparse.update({key: count for key, count in missing.items() if key not in sparse})
    env, model = solver_model(limit, memory_gb)
    try:
        x = model.addVars(sites, vtype=gp.GRB.BINARY)
        model.addConstr(x.sum() == budget)
        active = set()

        def add_patterns(patterns):
            for key, count in patterns.items():
                loss = model.addVar(lb=0, ub=1, obj=count)
                mask = int.from_bytes(key, "little")
                model.addConstr(loss + gp.quicksum(x[i] for i in bits(mask)) >= 1)
                active.add(key)

        add_patterns(sparse)
        rounds = 0
        nodes = 0
        solver_time = 0.
        status = "time_limit"
        built = perf_counter()
        while incumbent < upper:
            remaining = limit - (perf_counter() - built)
            if remaining <= 0:
                break
            for i in range(sites):
                x[i].Start = int(i in best)
            model.Params.TimeLimit = remaining
            model.optimize()
            rounds += 1
            nodes += int(model.NodeCount)
            solver_time += model.Runtime
            if np.isfinite(model.ObjBound) and abs(model.ObjBound) < 1e50:
                upper = min(upper, total - unavoidable - ceil(model.ObjBound - 1e-5))
            if model.SolCount:
                selected = [i for i in range(sites) if x[i].X > .5]
                assert len(selected) == budget
                missing = _uncovered_patterns(drops, selected, delta)
                assert missing.pop(zero, 0) == unavoidable
                score = total - unavoidable - sum(missing.values())
                if score > incumbent:
                    best, incumbent = selected, score
            if incumbent > upper:
                raise ArithmeticError("Full-layout score exceeds the pair-coverage upper bound")
            if incumbent == upper:
                break
            if model.Status != gp.GRB.OPTIMAL:
                status = "memory_limit" if model.Status == gp.GRB.MEM_LIMIT else "time_limit"
                break
            new = {k: v for k, v in missing.items() if k not in active}
            if not new:
                raise ArithmeticError("Restricted optimum left no missing pattern to separate")
            add_patterns(new)
        return dict(status="optimal" if upper == incumbent else status, objective=incumbent,
                    bound=upper, gap=(upper-incumbent)/max(1,incumbent),
                    layout=sum(1 << i for i in best), elapsed=perf_counter()-start,
                    build_seconds=built-start, solver_seconds=solver_time, nodes=nodes,
                    representation="weighted_pair_patterns", rounds=rounds,
                    patterns=len(active), unavoidable_pairs=unavoidable)
    finally:
        model.dispose()
        env.dispose()
