"""Generate one time-zero pressure signature per burst from original EPANET inputs."""
import hashlib
import json
import re
import tempfile
import warnings
from pathlib import Path

import networkx as nx
import numpy as np

warnings.filterwarnings("ignore", message="pkg_resources is deprecated as an API.*")
import wntr
from wntr.epanet.toolkit import ENepanet
from wntr.epanet.util import EN

ROOT = Path(__file__).resolve().parents[1]
FOOT = 0.3048
PSI_PER_FOOT = 0.4333
GPM_TO_LPS = 0.0630901964


def site_order(model, names, demands):
    """Start at the largest demand. Repeatedly maximize distance to selected sites."""
    graph = nx.Graph()
    for _, link in model.links():
        a, b = link.start_node_name, link.end_node_name
        length = float(getattr(link, "length", 0.0))
        if not graph.has_edge(a, b) or graph[a][b]["length"] > length:
            graph.add_edge(a, b, length=length)
    position = int(np.argmax(demands))
    nearest = np.full(len(names), np.inf)
    result = []
    for _ in range(len(names)):
        result.append(position)
        distances = nx.single_source_dijkstra_path_length(graph, names[position], weight="length")
        nearest = np.minimum(nearest, [distances.get(n, np.inf) for n in names])
        nearest[result] = -1
        position = int(np.argmax(nearest))
    return np.array(result)


def numerical_input(name, raw):
    inp = raw.decode("latin-1")
    if not re.search(r"(?im)^\s*Units\s+GPM\b", inp):
        raise ValueError("This conversion requires GPM inputs.")
    inp, n1 = re.subn(r"(?im)^(\s*Accuracy\s+)\S+", r"\g<1>0.00001", inp)
    inp, n2 = re.subn(r"(?im)^(\s*Trials\s+)\S+", r"\g<1>200", inp)
    if (n1, n2) != (1, 1):
        raise ValueError("Unexpected EPANET numerical options")
    if name == "ky17":
        # Newton damping resolves an unbalanced time-zero hydraulic solution.
        inp, changed = re.subn(r"(?im)^(\s*DAMPLIMIT\s+)\S+", r"\g<1>0.01", inp)
        assert changed == 1
    if name == "ky15":
        # Demand-driven simulation gives negative baseline pressure at eight KY 15 demand nodes.
        inp = inp.replace("[OPTIONS]", "[OPTIONS]\n DEMAND MODEL PDA\n MINIMUM PRESSURE 0\n REQUIRED PRESSURE 20\n PRESSURE EXPONENT 0.5")
    return inp


def generate(name, reference_lps=10.0):
    source = ROOT / "data" / "networks" / (name + ".inp")
    model = wntr.network.WaterNetworkModel(str(source))
    raw = source.read_bytes()
    inp = numerical_input(name, raw)
    coefficient = reference_lps / GPM_TO_LPS / np.sqrt(40 * PSI_PER_FOOT / FOOT)
    ignored = []
    with tempfile.TemporaryDirectory(prefix="rwdn_") as folder:
        scratch = Path(folder)
        working = scratch / "model.inp"
        working.write_bytes(inp.encode("latin-1"))
        ep = ENepanet(version=2.2)
        ep.ENopen(str(working), str(scratch / "run.rpt"), str(scratch / "run.bin"))
        try:
            ep.ENopenH()
            def solve():
                ep.ENinitH(10)
                ep.ENrunH()
                return ep.errcode
            if solve():
                raise ValueError("Baseline failed to converge")
            ids = model.junction_name_list
            indices = [ep.ENgetnodeindex(n) for n in ids]
            demands = np.array([ep.ENgetnodevalue(j, EN.DEMAND) for j in indices])
            # Kentucky cases use all consumer junctions. The Net2 illustration retains all junctions.
            active = np.flatnonzero(demands > 0) if name != "net2" else np.arange(len(ids))
            if name == "ky15":
                active = np.array([i for i in active
                                   if ep.ENgetnodevalue(indices[i], EN.BASEDEMAND) > 0
                                   and ep.ENgetnodevalue(indices[i], EN.PRESSURE)*FOOT/PSI_PER_FOOT > .001])
            sites = [ids[i] for i in active]
            indices = [indices[i] for i in active]
            def pressures():
                return np.array([ep.ENgetnodevalue(j, EN.PRESSURE) for j in indices]) * FOOT / PSI_PER_FOOT
            base = pressures()
            responses, events, discharges, min_pressures = [], [], [], []
            for k, j in enumerate(indices):
                if ep.ENgetnodevalue(j, EN.EMITTER) != 0:
                    raise ValueError("Existing emitter at a candidate junction")
                ep.ENsetnodevalue(j, EN.EMITTER, coefficient)
                status = solve()
                p = pressures()
                ep.ENsetnodevalue(j, EN.EMITTER, 0)
                if status or not np.isfinite(p).all() or p.min() <= 0:
                    ignored.append(dict(event=sites[k], code=int(status), min_head=float(p.min())))
                    continue
                responses.append(base - p)
                events.append(sites[k])
                discharges.append(reference_lps * np.sqrt(p[k] / 40))
                min_pressures.append(float(p.min()))
            if solve():
                raise ValueError("Failed to restore baseline")
            np.testing.assert_allclose(pressures(), base, rtol=0, atol=0.0005)
            ep.ENcloseH()
        finally:
            ep.ENclose()
    ranked = site_order(model, sites, demands[active])
    dest = ROOT / "data" / "signatures"
    if reference_lps != 10.0:
        dest = dest / ("size" + format(reference_lps,"g"))
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / (name + ".npz"), events=events, sites=sites, order=ranked,
                        baseline=base, drops=np.array(responses), flow_lps=discharges,
                        min_pressures=min_pressures,
                        xy=np.array([model.get_node(n).coordinates for n in sites]))
    meta = dict(network=name, sha256=hashlib.sha256(raw).hexdigest(), junctions=len(ids),
                pipes=model.num_pipes, sites=len(sites), events=len(events), reference_lps=reference_lps,
                pressure_units="m water head", flow_units="L/s", baseline_min=float(base.min()),
                flow_range=[float(np.min(discharges)),float(np.max(discharges))], excluded=ignored)
    (dest / (name + ".json")).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(name, "sites", len(sites), "retained", len(events), "excluded", len(ignored), flush=True)
