"""Find the minimum installed sites needed to identify every all-site identifiable burst."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import gurobipy as gp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reliablewdn.optimize import solver_model
from reliablewdn.problem import bits, load_problem, minimal
from scripts.placement_experiments import save


def minimum_cover(site_count, masks):
    env, model = solver_model(limit=3600)
    try:
        installed = model.addVars(site_count, vtype=gp.GRB.BINARY)
        model.setObjective(installed.sum(), gp.GRB.MINIMIZE)
        # Hitting a subset also hits every comparison containing that subset.
        for mask in minimal(masks):
            model.addConstr(gp.quicksum(installed[i] for i in bits(mask)) >= 1)
        model.optimize()
        if model.Status != gp.GRB.OPTIMAL:
            raise RuntimeError(f"Minimum cover not proved optimal (status {model.Status})")
        sites = [i for i in range(site_count) if installed[i].X > 0.5]
        assert len(sites) == round(model.ObjVal) == round(model.ObjBound)
        return sites
    finally:
        model.dispose()
        env.dispose()


def solve_network(number):
    network = f"ky{number}"
    problem = load_problem(network, .10)
    comparisons = set().union(*problem.families)
    locations = minimum_cover(problem.m, comparisons)
    print(f"{network}: {len(locations)} sensors identify all {len(problem.eligible)} "
          "distinguishable burst locations", flush=True)
    return dict(network=network, candidate_sites=problem.m, retained_bursts=len(problem.events),
                identifiable_bursts=len(problem.eligible), minimum_sites=len(locations),
                sites=[problem.sites[i] for i in locations])


if __name__ == "__main__":
    # Start the two largest networks first so smaller instances can finish alongside them.
    order = [12, 17] + [i for i in range(1, 19) if i not in (12, 17)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = dict(zip(order, pool.map(solve_network, order)))
    save(ROOT / "results" / "full_observability.json",
         dict(tolerance_m=0.10, all_sensors_working=True,
              networks=[rows[i] for i in range(1, 19)]))
