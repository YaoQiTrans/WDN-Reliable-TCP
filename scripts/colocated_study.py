"""Enumerate five-instrument allocations on the Kentucky shortlists, including all optimal ties."""
import argparse
from fractions import Fraction
from itertools import combinations, combinations_with_replacement
from math import comb
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reliablewdn.enumerate import prepare
from reliablewdn.problem import load_problem, marginal_count, probability_weights
from scripts.placement_experiments import OUT, SETTINGS, save


def bpc_candidates(values, junctions, delta):
    # Xing's BPC uses binary junction decisions. Count its missed pairs by site subsets.
    mask = 1 << np.arange(values.shape[1])
    histogram = np.zeros(1 << len(mask), dtype=np.int64)
    for i in range(1, len(values)):
        seen = (np.abs(values[:i] - values[i]) > delta) @ mask
        np.add.at(histogram, seen, 1)
    for i in range(len(mask)):
        levels = histogram.reshape(-1, 2, 1 << i)
        levels[:, 1] += levels[:, 0]
    domain = (np.diff(junctions, axis=1) != 0).all(axis=1)
    coverage = comb(len(values), 2) - histogram[(len(histogram)-1) ^ mask[junctions[domain]].sum(axis=1)]
    return np.flatnonzero(domain)[coverage == coverage.max()], int(coverage.max())


def study(network, delta):
    p_settings = SETTINGS if delta == .1 else [(.1,.9)]
    budget = 5
    problem = load_problem(network,18,delta)
    keys, unique, joint = prepare(problem,budget)
    layouts = np.array(list(combinations_with_replacement(range(problem.m),budget)))
    bits = np.left_shift(np.uint64(1),np.arange(problem.m,dtype=np.uint64))
    alarms = np.asarray(problem.alarms,dtype=np.uint64)
    with np.load(ROOT/"data/signatures"/(network+".npz")) as archive:
        values = archive["drops"][:,archive["order"][:18]]
    bpc,bpc_best = bpc_candidates(values,layouts,delta)
    scores = np.empty((len(p_settings),2,len(layouts)),dtype=np.int32)
    for start in range(0,len(layouts),256):
        block = bits[layouts[start:start+256]]
        stop = start + len(block)
        whole = np.bitwise_or.reduce(block,axis=1)
        nominal = unique[np.searchsorted(keys,whole)]
        detectors = sum((unit[:,None] & alarms) != 0 for unit in block.T)
        successes = []
        for size in range(1,budget+1):
            count = np.zeros(nominal.shape,dtype=np.int32)
            for columns in combinations(range(budget),size):
                surviving = np.bitwise_or.reduce(block[:,columns],axis=1)
                index = np.searchsorted(keys,surviving)
                count += joint[index]
            successes.append(count.astype(np.int64))
        by_p = {}
        for j,(p,r) in enumerate(p_settings):
            if p not in by_p:
                weights,den = probability_weights(budget,p)
                by_p[p] = (sum(w*c for w,c in zip(weights[1:],successes)),den)
            mass,den = by_p[p]
            target = Fraction(str(r))
            scores[j,0,start:stop] = (nominal & (detectors>=marginal_count(p,r))).sum(axis=1)
            scores[j,1,start:stop] = (target.denominator*mass>=target.numerator*den).sum(axis=1)

    rows = []
    used = 1+np.count_nonzero(np.diff(layouts,axis=1),axis=1)
    for (p,r),(m1,m2) in zip(p_settings,scores):
        assert np.all(m2 <= m1)
        best1 = m1 == m1.max()
        best2 = m2 == m2.max()
        def names(idx):
            return [problem.sites[i] for i in layouts[idx]]
        rows.append(dict(p=p,rho=r,bpc=bpc_best,bpc_ties=len(bpc),bpc_min=int(m2[bpc].min()),
                         bpc_max=int(m2[bpc].max()),m1=int(m1.max()),m1_ties=int(best1.sum()),
                         m1_min=int(m2[best1].min()),m1_max=int(m2[best1].max()),
                         m2=int(m2.max()),m2_ties=int(best2.sum()),m1_sites=names(m1.argmax()),
                         m2_sites=names(m2.argmax()),m2_junctions=[int(used[best2].min()),int(used[best2].max())]))
    return dict(network=network,delta=delta,tau=problem.tau,eligible=len(problem.eligible),
                  layouts=len(layouts),settings=rows)


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("networks",nargs="*",type=int,default=list(range(1,19)))
    args=ap.parse_args()
    for i in args.networks:
        for delta in (.1,.2,.5):
            target=OUT/f"short_ky{i}_{delta:g}.json"
            if not target.exists():
                save(target,study(f"ky{i}",delta))
        print("Completed shortlist",i,flush=True)
