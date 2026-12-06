"""Presolve for unrestricted co-location, where each junction can receive the full budget."""
from dataclasses import replace

import numpy as np

from .problem import minimal, popcount


def maximal_sites(problem):
    """Return a physically named representative for every inclusion-maximal coverage column."""
    rows = sorted(set(problem.alarms).union(*problem.families))
    if not rows:
        return problem
    width = (problem.m + 7) // 8
    data = b"".join(row.to_bytes(width, "little") for row in rows)
    packed = np.frombuffer(data, dtype=np.uint8).reshape(len(rows), width)
    binary = np.unpackbits(packed, axis=1, count=problem.m, bitorder="little")
    columns = [int.from_bytes(row.tobytes(), "little") for row in
               np.packbits(binary.T, axis=1, bitorder="little")]
    representatives = {}
    for i, column in enumerate(columns):
        representatives.setdefault(column, i)
    retained = []
    for col in sorted(representatives, key=popcount, reverse=True):
        if not any(col & other == col for other in retained):
            retained.append(col)
    indices = sorted(representatives[col] for col in retained)
    masks = (binary[:, indices].astype(np.uint8))
    projected = {mask: int.from_bytes(row.tobytes(), "little") for mask, row in
                 zip(rows, np.packbits(masks, axis=1, bitorder="little"))}
    families = []
    rivals = []
    for family, witnesses in zip(problem.families, problem.rivals):
        names = {projected[row]: witness for row, witness in zip(family, witnesses)}
        keep = minimal(names)
        families.append(keep)
        rivals.append([names[row] for row in keep])
    alarms = [projected[mask] for mask in problem.alarms]
    return replace(problem, sites=[problem.sites[i] for i in indices], families=families,
                   rivals=rivals, alarms=alarms,
                   service_families=[minimal((*f, a)) for f, a in zip(families, alarms)])
