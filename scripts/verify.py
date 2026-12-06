"""Verify Net2 optima, a KY 2 cut and exact service probabilities."""
from fractions import Fraction
from itertools import combinations, combinations_with_replacement
from pathlib import Path
import random
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from reliablewdn.optimize import coverage_suffices, failure, make_cut, solve_master, solve_direct
from reliablewdn.enumerate import prepare
from reliablewdn.problem import layout_scores, with_site_capacities, identifiable, load_problem, marginal_count, minimal, popcount, probability_weights, submasks
from scripts.placement_experiments import save


def check_net2_reference():
    """Enumerate the two-gauge designs and verify the separate full-pair cover."""
    with np.load(ROOT / "data" / "signatures" / "net2.npz") as data:
        sites = data["sites"].tolist()
        drops = data["drops"]
        events = data["events"].tolist()
    by_site = np.abs(drops[:, None, :] - drops[None, :, :]) > 0.10
    upper = np.triu_indices(len(drops), 1)
    distinguishes = by_site[upper]
    diagonal = np.eye(len(drops), dtype=bool)
    single_identifies = (by_site | diagonal[:, :, None]).all(axis=1)
    alarms = np.abs(drops) > 0.10
    burst27 = events.index("27")
    assert round(drops[burst27, sites.index("3")],3) == .018
    assert round(drops[events.index("7"), sites.index("3")],3) == .925
    layouts = []
    for i, j in combinations_with_replacement(range(len(sites)), 2):
        covered = by_site[:, :, i] | by_site[:, :, j]
        nominal = (covered | diagonal).all(axis=1)
        # Independent 10% outages give weights 81, 9, 9 and 1 out of 100.
        joint_both = nominal & (alarms[:, i] | alarms[:, j])
        id_mass = (81 * joint_both + 9 * (single_identifies[:, i] & alarms[:, i])
                   + 9 * (single_identifies[:, j] & alarms[:, j]))
        layouts.append(dict(sites=[sites[i], sites[j]],
                            pairs=int(covered[upper].sum()), nominal=int(nominal.sum()), nominal_joint=int(joint_both.sum()),
                            m1=int((nominal & (alarms[:, i] | alarms[:, j])).sum()),
                            m2=int((id_mass >= 90).sum())))
    optima = {}
    for model, score in (("BPC", "pairs"), ("M1", "m1"), ("M2", "m2")):
        candidates = [row for row in layouts if model != "BPC" or len(set(row["sites"])) == 2]
        best = max(row[score] for row in candidates)
        optima[model] = [row for row in candidates if row[score] == best]
    colocated = [row for row in layouts if len(set(row["sites"])) == 1]
    assert len(layouts) == 630 and len(colocated) == 35
    assert max(row["m1"] for row in colocated) == max(row["m2"] for row in colocated) == 6
    assert [row["sites"] for row in optima["BPC"]] == [["3", "18"], ["3", "19"], ["3", "32"]]
    assert optima["BPC"][0]["pairs"] == 503
    problem = load_problem("net2",0,.1)
    for model,method in (("M1","m1"),("M2","certified")):
        score = model.lower()
        checked = solve_master(problem,2,.1,.9,method,3600)
        assert checked["status"] == "optimal" and checked["objective"] == optima[model][0][score]

    # Distinct thresholds make the alarm condition binding in a measured signature.
    high_alarm = load_problem("net2",0,.10,.50)
    high_alarm = with_site_capacities(high_alarm,[2]*high_alarm.m)
    scores = [layout_scores(high_alarm,(3<<(2*i)) if i==j else (1<<(2*i))|(1<<(2*j)),.10,.90)
              for i,j in combinations_with_replacement(range(len(sites)),2)]
    exact = {m:max(row[m] for row in scores) for m in ("m1","m2")}
    assert exact["m1"] == 9 and exact["m2"] == 7
    for checked in (solve_direct(high_alarm,2,.10,.90), solve_master(high_alarm,2,.10,.90,"cuts"),
                    solve_master(high_alarm,2,.10,.90)):
        assert checked["status"] == "optimal" and checked["objective"] == 7
    for second in ("30","36"):
        cols = [sites.index("3"),sites.index(second)]
        assert round(drops[burst27,cols[1]],3) == .241
        assert single_identifies[burst27,cols[1]] and np.all(np.abs(drops[burst27,cols]) < .50)

    cover = distinguishes[distinguishes.any(axis=1)]
    single_site_pairs = cover[cover.sum(axis=1) == 1]
    forced = np.flatnonzero(single_site_pairs.any(axis=0)).tolist()
    assert len(cover) == 572
    assert {sites[i] for i in forced} == {"3", "10", "19", "21", "30", "36"}
    remaining = cover[~cover[:, forced].any(axis=1)]
    assert len(remaining) == 7
    other_sites = sorted(set(range(len(sites))) - set(forced))
    assert not any(remaining[:, extra].any(axis=1).all()
                   for extra in combinations(other_sites, 2))
    selected = forced + [sites.index(name) for name in ("2", "32", "34")]
    assert cover[:, selected].any(axis=1).all()
    return dict(net2_two_gauge_optima=optima, net2_full_cover_pairs=len(cover),
                net2_full_cover_minimum=len(selected), net2_high_alarm_m2=exact["m2"])


def check_ky2_cut_example():
    """Check the cut for junction J-335 against every five-instrument allocation on the shortlist."""
    problem = load_problem("ky2",18,.10)
    event = problem.eligible.index("J-335")
    keys, _, identified = prepare(problem,5)
    junctions = np.array(list(combinations_with_replacement(range(18),5)))
    bits = np.left_shift(np.uint64(1),np.arange(18,dtype=np.uint64))
    units = bits[junctions]
    weights,den = probability_weights(5,.1)
    mass = np.zeros(len(units),dtype=np.int64)
    for k in range(1,6):
        for cols in combinations(range(5),k):
            locations = np.bitwise_or.reduce(units[:,cols],axis=1)
            mass += weights[k]*identified[np.searchsorted(keys,locations),event]
    with np.load(ROOT/"data/signatures/ky2.npz") as archive:
        drops=archive["drops"][:,archive["order"][:18]]
        events=archive["events"].tolist()
        for other,expected in [("J-671",{"J-713","J-756"}),("J-228",{"J-380","J-698","J-713"})]:
            chosen=np.abs(drops[events.index("J-335")]-drops[events.index(other)])>.1
            assert {s for s,yes in zip(problem.sites,chosen) if yes}==expected
    counts={s:(junctions==problem.sites.index("J-"+s)).sum(axis=1) for s in ("380","698","713","756")}
    rhs=counts["380"]+sum(np.maximum(0,counts[s]-1) for s in ("698","713","756"))
    served=1000*mass >= 985*den
    assert np.all(rhs[served] >= 1)
    def exact(names):
        s=sorted(problem.sites.index("J-"+str(i)) for i in names)
        return str(Fraction(int(mass[(junctions==s).all(axis=1)].item()),den))
    result=dict(layouts=len(junctions),feasible=int(served.sum()),initial=exact([124,698,713,752,756]),
                add_380=exact([380,698,713,752,756]),backup_713=exact([713,698,713,752,756]))
    assert result["initial"]=="981/1000" and result["add_380"]=="9891/10000"
    return {"ky2_cut":result}


def check_families():
    randomizer=random.Random(412)
    p=Fraction(1,10)
    stats=dict(layout_targets=0,cut_checks=0,probability_checks=0)
    for _ in range(60):
        family=minimal(randomizer.sample(range(1,64),randomizer.randint(2,9)))
        common=63
        for row in family:
            common &= row
        all_probs={}
        for x in range(64):
            w,d=probability_weights(popcount(x),p)
            direct=Fraction(sum(w[popcount(s)] for s in submasks(x) if identifiable(family,s)),d)
            assert direct==1-failure(family,x,p)
            all_probs[x]=direct
            stats["probability_checks"]+=1
        for rho in [Fraction(85,100),Fraction(9,10),Fraction(985,1000),Fraction(99,100)]:
            q=marginal_count(p,rho)
            for x in range(64):
                b=popcount(x)
                low=min(popcount(row&x) for row in family)
                split=popcount(common&x)>=q or low>=q+1
                yes=all_probs[x]>=rho
                assert not yes or low>=q
                if coverage_suffices(q,len(family),b,p,rho):
                    assert yes==(low>=q)
                if rho==1-p**q:
                    assert not yes or split
                    if coverage_suffices(q+1,len(family),b,p,rho):
                        assert yes==split
                if low>=q and not yes:
                    outside=make_cut(family,x,p,rho)
                    assert not outside&x
                    assert all(outside&other or prob<rho for other,prob in all_probs.items())
                    stats["cut_checks"]+=1
                stats["layout_targets"]+=1
    return stats


if __name__=="__main__":
    result={**check_net2_reference(),**check_ky2_cut_example(),**check_families()}
    save(ROOT/"results/verification.json",result)
    print(result)
