"""Exact maximum pair coverage with a binary partition of the candidate sites."""
import ctypes
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.cluster.hierarchy import linkage


def solve_pair_cover(drops, budget, delta, limit):
    start = perf_counter()
    events, sites = drops.shape
    rng = np.random.default_rng(2026)
    a,b = rng.integers(events, size=(2,512))
    sample = (np.abs(drops[a]-drops[b]) > delta).T
    # The tree orders the exact search. Bounds and scores use every pair.
    children = linkage(sample, method="ward")[:, :2].astype(np.int32, order="C")
    data = np.ascontiguousarray(drops.T, dtype=np.float64)
    chosen = np.empty(budget, dtype=np.int32)
    record = np.zeros(5)
    library = "pair_cover.dll" if os.name == "nt" else "pair_cover.so"
    native = ctypes.CDLL(str(Path(__file__).resolve().parents[1]/"output"/library))
    function = native.pair_search
    fp = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    ip = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    function.argtypes = [fp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
                         ip, ctypes.c_double, ip, fp]
    status = function(data,events,sites,budget,delta,children,limit,chosen,record)
    if status:
        raise RuntimeError(f"Pair search returned {status}")
    value, upper = map(int, record[:2])
    elapsed = perf_counter()-start
    return dict(status="optimal" if value==upper else "time_limit", objective=value, bound=upper,
                layout=sum(1<<int(i) for i in chosen), elapsed=elapsed, build_seconds=elapsed-record[3],
                solver_seconds=record[3], gap=(upper-value)/max(value,1), nodes=int(record[4]))
