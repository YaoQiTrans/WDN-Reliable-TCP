"""Exact placement with event-specific coverage certificates and rival cuts."""
from collections import Counter
from functools import lru_cache
from math import comb, isfinite
from time import perf_counter

import gurobipy as gp
from gurobipy import GRB

from .problem import (bits, identifiable, marginal_count, minimal, popcount,
                      probability_weights, rational, submasks)


@lru_cache(maxsize=100000)
def _fail_probability(projected, p):
    """Probability of the union of 'all distinguishing gauges are off' events."""
    if not projected:
        return rational(0)
    if projected[0] == 0:
        return rational(1)
    involved = 0
    for row in projected:
        involved |= row
    if len(projected) > popcount(involved):
        w, d = probability_weights(popcount(involved),p)
        lost = sum(w[popcount(s)] for s in submasks(involved) if not identifiable(projected,s))
        return rational(lost) / d
    unions = {}
    for row in projected:
        update = Counter({row:1})
        for old, coefficient in unions.items():
            update[row | old] -= coefficient
        for key, change in update.items():
            value = unions.get(key, 0) + change
            if value:
                unions[key] = value
            else:
                unions.pop(key, None)
    return sum(coef * p ** popcount(mask) for mask,coef in unions.items())


def failure(family, layout, p):
    return _fail_probability(minimal(mask & layout for mask in family), p)


def coverage_suffices(k, r, budget, p, rho):
    retained = sum(comb(budget,j)*p**j*(1-p)**(budget-j) for j in range(min(k,budget+1)))
    return max(retained, 1-r*p**k) >= rho


def failed_comparisons(family, layout, p, rho):
    """Keep comparisons for which the probability of any failure exceeds 1-rho."""
    threshold = 1-rho
    ordered = sorted(family, key=lambda row: (popcount(row & layout),popcount(row), row))
    chosen = []
    for row in ordered:
        chosen.append(row)
        if failure(chosen, layout, p) > threshold:
            break
    for row in reversed(chosen.copy()):
        trial = [r for r in chosen if r != row]
        if failure(trial, layout, p) > threshold:
            chosen = trial
    return chosen


def make_cut(family, layout, p, rho):
    """Return uninstalled sensors in the union of the selected comparison sets."""
    useful = 0
    for row in failed_comparisons(family, layout, p, rho):
        useful |= row
    return useful & ~layout


def solver_model(limit, memory_gb=6):
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()
    model = gp.Model(env=env)
    model.Params.Threads = 1
    model.Params.Seed = 0
    model.Params.SoftMemLimit = memory_gb
    model.Params.MIPGap = 0
    model.Params.MIPGapAbs = 0
    model.Params.FeasibilityTol = 1e-9
    model.Params.IntFeasTol = 1e-9
    model.Params.TimeLimit = limit
    return env, model


def solve_master(problem, budget, p, rho, method="certified", limit=120, on_cut=None):
    start = perf_counter()
    _fail_probability.cache_clear()
    p, rho = rational(p), rational(rho)
    q = marginal_count(p,rho)
    groups = (Counter(zip(problem.families, problem.alarms)) if method == "m1"
              else Counter((family, 0) for family in problem.service_families))
    env, model = solver_model(limit)
    try:
        x = model.addVars(problem.m, vtype=GRB.BINARY)
        model.addConstr(x.sum() == budget)
        for j in range(1, problem.m):
            if problem.sites[j] == problem.sites[j-1]:
                model.addConstr(x[j] <= x[j-1])
        families, zvars, unchecked = [], [], []
        stats = Counter()
        expressions = {}
        def count(mask):
            if mask not in expressions:
                expressions[mask] = gp.quicksum(x[i] for i in bits(mask))
            return expressions[mask]
        for (fam, alarm), mult in groups.items():
            z = model.addVar(vtype=GRB.BINARY, obj=mult)
            idx = len(families)
            families.append(fam)
            zvars.append(z)
            if method=="m1":
                for mask in fam:
                    model.addConstr(count(mask) >= z)
                model.addConstr(count(alarm) >= q*z)
                continue
            simple = coverage_suffices(q,len(fam),budget,p,rho)
            aligned = 1-p**q == rho
            if method=="certified" and not simple and aligned:
                common = fam[0]
                for row in fam[1:]:
                    common &= row
                branch = model.addVar(vtype=GRB.BINARY) if popcount(common)>=q else 0
                if not isinstance(branch,int):
                    model.addConstr(branch <= z)
                    model.addConstr(count(common) >= q*branch)
                for mask in fam:
                    model.addConstr(count(mask) >= (q+1)*z - branch)
                if coverage_suffices(q+1,len(fam),budget,p,rho):
                    stats["compact_split_events"] += mult
                else:
                    unchecked.append(idx)
                    stats["oracle_events"] += mult
            else:
                for mask in fam:
                    model.addConstr(count(mask) >= q*z)
                if method=="certified" and simple:
                    stats["compact_cover_events"] += mult
                else:
                    unchecked.append(idx)
                    stats["oracle_events"] += mult
        model.ModelSense = GRB.MAXIMIZE
        remembered = {}
        if unchecked:
            model.Params.LazyConstraints = 1
        def callback(cb, where):
            if where != GRB.Callback.MIPSOL:
                return
            vals = cb.cbGetSolution(x)
            layout = sum(1<<j for j,v in vals.items() if v>.5)
            if popcount(layout) != budget:
                return
            claims = cb.cbGetSolution(zvars)
            for j in unchecked:
                if claims[j] < .5:
                    continue
                key=(j,layout)
                if key not in remembered:
                    fam=families[j]
                    missed = failure(fam,layout,p) > 1-rho
                    remembered[key] = make_cut(fam,layout,p,rho) if missed else None
                    stats["oracle_calls"] += 1
                outside=remembered[key]
                if outside is not None:
                    cb.cbLazy(zvars[j] <= count(outside))
                    stats["cut_submissions"] += 1
                    if on_cut is not None:
                        on_cut(families[j], layout, outside, stats["cut_submissions"])
        model.update()
        nrow,nvar=model.NumConstrs,model.NumVars
        if unchecked:
            model.optimize(callback)
        else:
            model.optimize()
        return result(model,start,nrow,nvar,
                      sum(1<<i for i in range(problem.m) if model.SolCount and x[i].X>.5),
                      dict(stats))
    finally:
        model.dispose()
        env.dispose()


def result(model,start,rows,cols,layout,stats):
    elapsed = perf_counter()-start
    bound = float(model.ObjBound)
    if not isfinite(bound) or abs(bound) >= GRB.INFINITY:
        bound = None
    gap = 0.0 if model.Status == GRB.OPTIMAL else None
    if gap is None and model.SolCount and model.ObjVal and isfinite(model.MIPGap):
        gap = float(model.MIPGap)
    return dict(status={GRB.OPTIMAL:"optimal",GRB.TIME_LIMIT:"time_limit",GRB.MEM_LIMIT:"memory_limit"}.get(model.Status,str(model.Status)),
                objective=int(round(model.ObjVal)) if model.SolCount else None,
                bound=bound, layout=layout if model.SolCount else None,
                elapsed=elapsed, solver_seconds=model.Runtime, build_seconds=elapsed-model.Runtime,
                gap=gap, nodes=model.NodeCount,
                rows=rows, variables=cols, solver_peak_gb=model.MaxMemUsed, **stats)


def solve_direct(problem,budget,p,rho,limit=60,memory_gb=6,log_file=None):
    """Deterministic equivalent with independent sensor failures on ordered installation slots."""
    start=perf_counter()
    groups=Counter(problem.service_families)
    w,d=probability_weights(budget,p)
    rho=rational(rho)
    env,model=solver_model(limit,memory_gb)
    try:
        if log_file is not None:
            model.Params.LogToConsole = 0
            model.Params.OutputFlag = 1
            model.Params.LogFile = str(log_file)
        y=model.addVars(budget,problem.m,vtype=GRB.BINARY)
        for t in range(budget):
            model.addConstr(y.sum(t,"*")==1)
        for j in range(problem.m):
            model.addConstr(y.sum("*",j)<=1)
        # Prefix ordering gives a unique slot assignment to each unordered layout.
        prefix=model.addVars(budget,problem.m,lb=0,ub=1)
        for t in range(budget):
            for j in range(problem.m):
                previous=prefix[t,j-1] if j else 0
                model.addConstr(prefix[t,j]==previous+y[t,j])
                if t+1<budget:
                    model.addConstr(previous>=prefix[t+1,j])
        # Factor the repeated slot/site sums without changing the state LP.
        used_masks={mask for family in groups for mask in family}
        slot_hits={}
        for mask in used_masks:
            indices=list(bits(mask))
            for t in range(budget):
                if len(indices)==1:
                    slot_hits[t,mask]=y[t,indices[0]]
                else:
                    hit=model.addVar(lb=0,ub=1)
                    model.addConstr(hit==gp.quicksum(y[t,j] for j in indices))
                    slot_hits[t,mask]=hit
        for family,mult in groups.items():
            z=model.addVar(vtype=GRB.BINARY, obj=mult)
            mass=gp.LinExpr()
            for online in range(1,1<<budget):
                v=model.addVar(lb=0,ub=1)
                for row in family:
                    model.addConstr(v<=gp.quicksum(slot_hits[t,row] for t in bits(online)))
                mass += (w[popcount(online)]/d)*v
            model.addConstr(mass>=float(rho)*z)
        model.ModelSense=GRB.MAXIMIZE
        model.update()
        rows,cols=model.NumConstrs,model.NumVars
        model.optimize()
        layout=sum(1<<j for j in range(problem.m)
                   if model.SolCount and sum(y[t,j].X for t in range(budget))>.5)
        return result(model,start,rows,cols,layout,{})
    finally:
        model.dispose()
        env.dispose()
