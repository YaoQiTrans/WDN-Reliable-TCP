"""Compute identification and alarm outcomes for subsets of candidate junctions."""
from itertools import combinations

import numpy as np

from .problem import ROOT


def prepare(problem, budget):
    """Return subset masks, identification outcomes and joint alarm/identification outcomes."""
    if problem.m > 64:
        raise ValueError("This enumeration uses at most 64 candidate bits")
    with np.load(ROOT/"data"/"signatures"/(problem.network+".npz")) as data:
        site_index={n:j for j,n in enumerate(data["sites"])}
        drops=data["drops"][:,[site_index[s] for s in problem.sites]]
    m=problem.m
    all_masks=[0]
    bit=np.left_shift(np.uint64(1),np.arange(m,dtype=np.uint64))
    for k in range(1,budget+1):
        ids=np.asarray(list(combinations(range(m),k)),dtype=np.int32)
        all_masks.extend(bit[ids].sum(axis=1).tolist())
    keys=np.sort(np.asarray(all_masks,dtype=np.uint64))
    event_index={n:j for j,n in enumerate(problem.events)}
    healthy=np.empty((len(keys),len(problem.eligible)),dtype=bool)
    # A raw row of zero certifies that the event is physically indistinguishable.
    eligible=[]
    for i,name in enumerate(problem.events):
        raw=(np.abs(drops-drops[i])>problem.delta).astype(np.uint64) @ bit
        raw=np.delete(raw,i)
        if not np.any(raw==0):
            eligible.append(name)
    if eligible!=problem.eligible:
        raise ValueError("Global observability disagrees with the optimization input")
    for j,name in enumerate(eligible):
        i=event_index[name]
        raw=(np.abs(drops-drops[i])>problem.delta).astype(np.uint64) @ bit
        raw=np.unique(np.delete(raw,i))
        ok=np.ones(len(keys),dtype=bool)
        for row in raw:
            ok &= (keys & row)!=0
        healthy[:,j]=ok
    alarm_masks = (np.abs(drops[[event_index[e] for e in eligible]]) > problem.tau).astype(np.uint64) @ bit
    joint = healthy & ((keys[:, None] & alarm_masks) != 0)
    return keys,healthy,joint
