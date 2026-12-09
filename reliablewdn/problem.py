"""Pressure comparisons and exact integer probabilities on installed sites."""
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
popcount = getattr(int, "bit_count", lambda x: bin(x).count("1"))


def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def minimal(masks):
    keep = []
    for mask in sorted(set(masks), key=lambda x: (popcount(x), x)):
        if not any(other & mask == other for other in keep):
            keep.append(mask)
    return tuple(keep)


@dataclass
class Problem:
    network: str
    sites: list
    events: list
    eligible: list
    families: list
    alarms: list
    rivals: list
    delta: float
    tau: float
    service_families: list

    @property
    def m(self):
        return len(self.sites)


def load_problem(network, delta, tau=None):
    tau = delta if tau is None else tau
    with np.load(ROOT / "data" / "signatures" / (network + ".npz")) as data:
        sites = data["sites"].tolist()
        events = data["events"].tolist()
        drops = data["drops"]
    weights = np.left_shift(np.uint64(1), np.arange(len(sites), dtype=np.uint64)) if len(sites)<=63 else None
    eligible, families, alarms, rivals = [], [], [], []
    for i, event in enumerate(events):
        separates = np.abs(drops-drops[i]) > delta
        if np.count_nonzero(~separates.any(axis=1))>1:
            continue
        if weights is None:
            encoded = np.packbits(separates,axis=1,bitorder="little")
            ds = [int.from_bytes(row.tobytes(),"little") for row in encoded]
        else:
            ds = (separates.astype(np.uint64) @ weights).tolist()
        witnesses = {}
        for j,k in enumerate(ds):
            if j!=i:
                witnesses.setdefault(k,events[j])
        family = minimal(witnesses)
        eligible.append(event)
        families.append(family)
        alarms.append(int.from_bytes(np.packbits(np.abs(drops[i])>tau,bitorder="little").tobytes(),"little"))
        rivals.append([witnesses[k] for k in family])
    # Each member has to be hit by the same online set. An existing subset of
    # the alarm set already enforces detection, so keep that family unchanged.
    service_families = [
        family if any(row & alarm == row for row in family)
        else minimal((*family, alarm))
        for family, alarm in zip(families, alarms)
    ]
    return Problem(network, sites, events, eligible, families, alarms, rivals, delta,
                   tau, service_families)


def submasks(mask):
    subset = mask
    while True:
        yield subset
        if not subset:
            break
        subset = (subset - 1) & mask


def rational(value):
    return value if isinstance(value, Fraction) else Fraction(str(value))


def probability_weights(budget, p):
    p = rational(p)
    a, d = p.numerator, p.denominator
    if not 0 < a < d:
        raise ValueError("Outage probability must be between zero and one")
    return [a ** (budget-k) * (d-a) ** k for k in range(budget+1)], d ** budget


def marginal_count(p, rho):
    p, rho = rational(p), rational(rho)
    if not 0 < rho < 1:
        raise ValueError("The service target must be between zero and one")
    q = 0
    while 1-p**q < rho:
        q += 1
    return q


def identifiable(family, online):
    return all(mask & online for mask in family)
