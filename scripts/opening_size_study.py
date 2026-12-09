"""Assess the selected sensor layouts against multiple admissible burst openings."""
from argparse import ArgumentParser
from fractions import Fraction
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reliablewdn.scoring import joint_probability_evaluator
from reliablewdn.problem import minimal
from scripts.placement_experiments import COUNTED_OUT, REFERENCE_BUDGET, read, save


def opening_path(net, budget):
    return COUNTED_OUT / f"opening_{net}_b{budget}.json"


def opening(net, budget=REFERENCE_BUDGET):
    results={}
    for method in ("m1","certified"):
        run=read(net, method, budget)
        if run["score"] is None:
            results[method]=None
            continue
        layouts=run["sites"]
        scenarios=[]
        for q in (10,8,12):
            base=ROOT/"data/signatures"
            source=(base if q==10 else base/f"size{q}")/(net+".npz")
            with np.load(source) as d:
                ids=[d["sites"].tolist().index(s) for s in layouts]
                events=d["events"].tolist()
                if q==10:
                    original=set(events)
                take=[i for i,e in enumerate(events) if e in original]
                scenarios.append((np.asarray(events)[take],d["drops"][take][:,ids]))
        true,main=scenarios[0]
        names=np.concatenate([s[0] for s in scenarios])
        values=np.vstack([s[1] for s in scenarios])
        mask = np.array([1<<i for i in range(len(layouts))],
                        dtype=np.int64 if len(layouts)<64 else object)
        joint = joint_probability_evaluator(run["p"])
        rho = Fraction(str(run["rho"]))
        service=0
        for e,row in zip(true,main):
            rivals=np.unique((np.abs(values[names!=e]-row)>.10)@mask)
            if 0 in rivals: continue
            alarm_mask = (np.abs(row) > .10) @ mask
            service += int(joint(minimal([int(alarm_mask),*map(int,rivals)])) >= rho)
        joint.cache_clear()
        assert service<=run["score"]["m2"]
        results[method]=dict(original=run["score"]["m2"],enlarged=service,
                             rivals_by_opening=[len(s[0]) for s in scenarios])
    return dict(network=net, budget=budget, **results)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("networks", type=int, nargs="*", default=list(range(1,19)))
    parser.add_argument("--budget",type=int,default=REFERENCE_BUDGET)
    args = parser.parse_args()
    for i in args.networks:
        save(opening_path(f"ky{i}",args.budget),opening(f"ky{i}",args.budget))
        print("Evaluated opening sizes on KY",i,flush=True)
