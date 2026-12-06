"""Audit every reported placement using individual pressure readings and exact state masses."""
from pathlib import Path
from collections import Counter
import json
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from reliablewdn.audit import from_readings
from reliablewdn.pair_cover import solve_pair_cover
from scripts.placement_experiments import BENCHMARK_CASES, OUT, SETTINGS, benchmark_path, path, save, settings


def read(file):
    return json.loads(file.read_text())


def verify(networks=range(1,19)):
    networks=tuple(networks)
    checked = ties = bpc_runs = resolution_checks = returned_layouts = 0
    statuses=Counter()
    for i in networks:
        net=f"ky{i}"
        sources={path(net,*setting) for setting in settings(i,"main")}
        if i==2:
            sources.update(path(net,*setting) for setting in settings(i,"curves"))
        if i<=6:
            sources.update(path(net,*setting,18) for setting in settings(i,"timing"))
        for number,b,r in BENCHMARK_CASES:
            if i==number:
                sources.update(benchmark_path(number,m,b,r) for m in ("direct","cuts","certified"))
        with np.load(ROOT/"data/signatures"/(net+".npz")) as archive:
            values=archive["drops"]
            names={s:j for j,s in enumerate(archive["sites"])}
            short_columns=archive["order"][:18]
        cases={}
        cache={}
        baseline=read(path(net,"bpc"))
        assert baseline["solver"]["status"]=="optimal"
        raw=from_readings(values[:,[names[s] for s in baseline["sites"]]],.1,.9,.1)
        assert all(raw[k]==baseline["score"][k] for k in ("pairs","nominal","nominal_joint","m1","m2"))
        assert abs(raw["expected"]-baseline["score"]["expected"])<1e-8
        bpc_runs+=1
        for source in sorted(sources):
            row=read(source)
            sol=row["solver"]
            statuses[sol["status"]]+=1
            assert row["threads"]==1 and row["limit"]==3600 and row["site_capacity"]==row["budget"]
            case=(row["candidates"],row["budget"],row["p"],row["rho"])
            if row["sites"] is not None:
                returned_layouts+=1
                assert len(row["sites"])==row["budget"]
                key=(tuple(sorted(row["sites"])),row["p"],row["rho"])
                if key not in cache:
                    cache[key]=from_readings(values[:,[names[s] for s in key[0]]],row["p"],row["rho"],.10)
                assert row["score"]==cache[key],source
                service=row["score"]["m1" if row["method"]=="m1" else "m2"]
                assert sol["objective"]<=service,source
                assert sol["bound"] is None or service<=sol["bound"]+1e-5,source
                if sol["status"]=="optimal":
                    assert service==round(sol["bound"])==sol["objective"],source
            if row["method"]!="m1":
                cases.setdefault(case,[]).append(row)
            checked+=1
        study=read(OUT/f"short_{net}_0.1.json")
        assert study["layouts"]==26334 and len(study["settings"])==len(SETTINGS)
        pairs=solve_pair_cover(values[:,short_columns],5,.10,3600)
        assert pairs["status"]=="optimal" and all(s["bpc"]==pairs["objective"] for s in study["settings"])
        for delta in (.2,.5):
            setting=read(OUT/f"short_{net}_{delta:g}.json")["settings"][0]
            layout=[names[s] for s in setting["m2_sites"]]
            assert from_readings(values[:,layout],.1,.9,delta)["m2"]==setting["m2"]
            resolution_checks+=1
        if i==2:
            high_failure=next(v for v in study["settings"] if v["p"]==.15 and v["rho"]==.9)
            assert sorted(high_failure["m2_sites"])==sorted(["J-53","J-698","J-698","J-713","J-713"])
            with np.load(ROOT/"data/signatures/ky2.npz") as archive:
                events=archive["events"].tolist()
            selected=values[:,[names[s] for s in ("J-53","J-698","J-713")]]
            true=events.index("J-479")
            signature=selected[true]
            masks=(np.abs(selected-signature)>.1) @ np.array([1,2,4])
            assert (masks[events.index("J-625")],masks[events.index("J-671")])==(2,4)
            competitors=np.delete(masks,true)
            alarm=(np.abs(signature)>.1) @ np.array([1,2,4])
            assert [y for y in range(8) if (y & alarm) and np.all(y & competitors)]==[6,7]
        for setting in study["settings"]:
            for m in ("m1","m2"):
                audit=from_readings(values[:,[names[s] for s in setting[m+"_sites"]]],setting["p"],setting["rho"],.1)
                assert audit[m]==setting[m],(net,setting,m)
            if setting["rho"] in (.9,.985) and setting["p"]==.1 and i<=6:
                m1=read(path(net,"m1",5,.1,setting["rho"],18))["solver"]
                assert m1["objective"]==round(m1["bound"])==setting["m1"]
                ties+=1
                for row in cases[(18,5,.1,setting["rho"])]:
                    assert row["solver"]["objective"]==setting["m2"]==round(row["solver"]["bound"])
                    ties+=1
        for records in cases.values():
            best=max((r["score"]["m2"] for r in records if r["score"] is not None),default=0)
            assert all(r["solver"]["bound"] is None or best<=r["solver"]["bound"]+1e-5 for r in records)
        op=read(OUT/f"opening_{net}.json")
        for method in ("m1","certified"):
            assert op[method]["enlarged"]<=op[method]["original"]==read(path(net,method))["score"]["m2"]
    result=dict(current_solver_runs=checked,solver_statuses=dict(statuses),returned_layouts_checked=returned_layouts,
                bpc_layouts=bpc_runs,shortlist_method_checks=ties,
                shortlist_bpc_optima_checked=len(networks),hydraulic_tolerance_winners_checked=resolution_checks,
                shortlist_networks=len(networks),certified_shortlist_winners_checked=len(networks)*len(SETTINGS)*2)
    if set(networks)==set(range(1,19)):
        save(OUT/"verification.json",result)
    print(result)


if __name__=="__main__":
    verify()
