"""Replay selected bursts as new input files and read total head independently."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import warnings

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
warnings.filterwarnings("ignore",message="pkg_resources is deprecated as an API.*")
from wntr.epanet.toolkit import ENepanet
from wntr.epanet.util import EN
from scripts.placement_experiments import save
from reliablewdn.hydraulics import FOOT, PSI_PER_FOOT, numerical_input


def fresh_heads(text,sites,scratch):
    inp=scratch/"replay.inp"
    inp.write_bytes(text.encode("latin-1"))
    model=ENepanet(version=2.2)
    model.ENopen(str(inp),str(scratch/"fresh.rpt"),str(scratch/"fresh.bin"))
    try:
        model.ENopenH()
        model.ENinitH(10)
        model.ENrunH()
        if model.errcode:
            raise ValueError(f"EPANET warning {model.errcode}")
        head=np.array([model.ENgetnodevalue(model.ENgetnodeindex(s),EN.HEAD) for s in sites])
        model.ENcloseH()
        return head*.3048
    finally:
        model.ENclose()


def baseline_diagnostic(text):
    with TemporaryDirectory() as folder:
        scratch = Path(folder)
        inp = scratch/"baseline.inp"
        inp.write_bytes(text.encode("latin-1"))
        ep = ENepanet(version=2.2)
        ep.ENopen(str(inp), str(scratch/"baseline.rpt"), str(scratch/"baseline.bin"))
        try:
            ep.ENopenH()
            ep.ENinitH(10)
            ep.ENrunH()
            status = ep.errcode
            consumer = [j for j in range(1, ep.ENgetcount(EN.NODECOUNT)+1)
                        if ep.ENgetnodetype(j) == EN.JUNCTION and ep.ENgetnodevalue(j,EN.BASEDEMAND)>0]
            heads = [ep.ENgetnodevalue(j,EN.PRESSURE)*FOOT/PSI_PER_FOOT for j in consumer]
            ep.ENcloseH()
            return dict(status=int(status), requested_demand_sites=len(consumer),
                        negative_pressure_sites=sum(v<0 for v in heads), minimum_pressure_m=min(heads))
        finally:
            ep.ENclose()


def main():
    output=[]
    for name in ("ky"+str(i) for i in range(1,19)):
        source=numerical_input(name,(ROOT/"data/networks"/(name+".inp")).read_bytes())
        coefficient=(10/.0630901964)/np.sqrt(40*.4333/.3048)
        with np.load(ROOT/"data/signatures"/(name+".npz")) as data, TemporaryDirectory() as folder:
            events,sites=data["events"].tolist(),data["sites"].tolist()
            base=fresh_heads(source,sites,Path(folder))
            for row in [0,len(events)//2,len(events)-1]:
                episode=source.replace("[EMITTERS]","[EMITTERS]\n"+f" {events[row]} {coefficient:.12f}",1)
                if episode==source:
                    episode=source.replace("[END]","[EMITTERS]\n"+f" {events[row]} {coefficient:.12f}\n[END]")
                if episode==source:
                    raise ValueError("Input has no terminal section")
                pressure=base-fresh_heads(episode,sites,Path(folder))
                error=float(np.max(abs(pressure-data["drops"][row])))
                output.append(dict(network=name,event=events[row],max_difference_m=error))
    worst=max(r["max_difference_m"] for r in output)
    if worst>.001:
        raise ValueError(output)
    exceptions = {}
    for name in ("ky15","ky17"):
        raw = (ROOT/"data/networks"/(name+".inp")).read_bytes()
        exceptions[name] = {mode:baseline_diagnostic(text) for mode,text in (
            ("archived",raw.decode("latin-1")), ("common_numerics",numerical_input("reference",raw)),
            ("study",numerical_input(name,raw)))}
    save(ROOT/"results/hydraulic_replay.json",dict(runs=output,max_difference_m=worst,baseline_diagnostics=exceptions))
    print("Fresh EPANET replays",len(output),"max difference (m)",worst)


if __name__=="__main__":
    main()
