"""Assess the selected sensor layouts against multiple admissible burst openings."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reliablewdn.problem import probability_weights
from scripts.placement_experiments import OUT, read, save


def opening(net):
    results={}
    for method in ("m1","certified"):
        run=read(net, method)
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
        weights,den=probability_weights(5,.1)
        mask=1<<np.arange(5)
        # At most 32 distinct distinguishing sets are possible for a fixed layout.
        service=0
        for e,row in zip(true,main):
            rivals=np.unique((np.abs(values[names!=e]-row)>.10)@mask)
            if 0 in rivals: continue
            alarm_mask = (np.abs(row) > .10) @ mask
            available=[y for y in range(1,32) if y & alarm_mask and np.all(y&rivals)]
            mass=sum(weights[bin(y).count("1")] for y in available)
            service+=int(10*mass>=9*den)
        assert service<=run["score"]["m2"]
        results[method]=dict(original=run["score"]["m2"],enlarged=service,
                             rivals_by_opening=[len(s[0]) for s in scenarios])
    return dict(network=net, **results)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("networks", type=int, nargs="*", default=list(range(1,19)))
    for i in parser.parse_args().networks:
        save(OUT/f"opening_ky{i}.json",opening(f"ky{i}"))
        print("Evaluated opening sizes on KY",i,flush=True)
