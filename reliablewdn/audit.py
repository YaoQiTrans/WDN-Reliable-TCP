"""Evaluate physical sensor layouts directly from hydraulic predictions."""
from fractions import Fraction
import numpy as np


def from_readings(values, p, rho, delta):
    events, budget = values.shape
    p, rho = Fraction(str(p)), Fraction(str(rho))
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
