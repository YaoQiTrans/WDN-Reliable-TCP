"""Score sensor layouts for detection and unique identification from pressure drops."""
from fractions import Fraction
from functools import lru_cache
import numpy as np
from .problem import minimal


def joint_probability_evaluator(p):
    """Exact probability that each comparison receives at least one functioning reading."""
    p = Fraction(str(p))
    @lru_cache(maxsize=65536)
    def joint(rows):
        if not rows:
            return Fraction(1)
        if rows[0] == 0:
            return Fraction(0)
        bit = rows[0] & -rows[0]
        working = tuple(row for row in rows if not row & bit)
        failed = minimal(row & ~bit for row in rows)
        return (1-p)*joint(working) + p*joint(failed)
    return joint


def _conditioned_scores(values, p, rho, delta, served_indices=None):
    """Condition on a reading being available; exact arithmetic also at large budgets."""
    events, budget = values.shape
    bits = np.array([1<<i for i in range(budget)], dtype=np.int64 if budget < 64 else object)
    all_bits = (1<<budget)-1
    joint = joint_probability_evaluator(p)
    pairs = nominal = nominal_joint = alarms = service = 0
    total = Fraction(0)
    for i,row in enumerate(values):
        diff = (np.abs(values-row)>delta) @ bits
        pairs += np.count_nonzero(diff[:i])
        diff[i] = all_bits
        if np.any(diff == 0):
            continue
        nominal += 1
        alarm = int((np.abs(row)>delta) @ bits)
        nominal_joint += int(alarm != 0)
        alarms += int(1-p**bin(alarm).count("1") >= rho)
        probability = joint(minimal([alarm,*map(int,np.unique(diff))]))
        service += int(probability >= rho)
        if served_indices is not None and probability >= rho:
            served_indices.append(i)
        total += probability
    joint.cache_clear()
    return dict(pairs=int(pairs), nominal=nominal, nominal_joint=nominal_joint,
                m1=alarms, m2=service, expected=float(total))


def from_readings(values, p, rho, delta, *, served_indices=None):
    events, budget = values.shape
    p, rho = Fraction(str(p)), Fraction(str(rho))
    if served_indices is not None or budget > 12 or p.denominator**budget > np.iinfo(np.int64).max:
        return _conditioned_scores(values,p,rho,delta,served_indices)
    bits = 1 << np.arange(budget)
    state = np.arange(1 << budget)
    weights = np.array([p.numerator**(budget-bin(k).count("1")) *
                        (p.denominator-p.numerator)**bin(k).count("1") for k in state], dtype=np.int64)
    denominator = p.denominator**budget
    indices = np.arange(events)
    pairs = nominal = nominal_joint = alarms = service = total_joint_mass = 0
    for i, row in enumerate(values):
        difference = (np.abs(values-row) > delta) @ bits
        pairs += np.count_nonzero(difference[:i])
        rival_masks = np.unique(difference[indices != i])
        if 0 in rival_masks:
            continue
        nominal += 1
        alarm_mask = (np.abs(row) > delta) @ bits
        nominal_joint += int(alarm_mask != 0)
        visible = int(np.sum(weights[(state & alarm_mask) != 0]))
        unique = np.all((state[:, None] & rival_masks) != 0, axis=1)
        surviving = int(np.sum(weights[unique & ((state & alarm_mask) != 0)]))
        total_joint_mass += surviving
        alarms += int(visible*rho.denominator >= denominator*rho.numerator)
        service += int(surviving*rho.denominator >= denominator*rho.numerator)
    assert service <= alarms
    return dict(pairs=int(pairs), nominal=nominal, nominal_joint=nominal_joint, m1=alarms,
                m2=service, expected=total_joint_mass/denominator)
