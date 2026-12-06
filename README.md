# Reliable placement of pressure sensors for burst identification in water distribution networks

This repository contains the code and network inputs for comparing pressure sensor layouts under a fixed installation budget. The models use simulated pressure drops to determine which burst locations a set of sensors can distinguish.

| Model | Placement objective |
| --- | --- |
| BPC — Budgeted pair coverage | Maximize the number of burst pairs distinguished by at least one selected site, following Eq. (6) of [Xing et al. (2022)](https://doi.org/10.1016/j.aei.2021.101484). |
| M1 — Reliable detection | Maximize the number of locations where detection meets the reliability target and the full sensor layout uniquely identifies the burst. |
| M2 — Reliable detection and identification | Maximize the number of locations where the same available readings both detect and uniquely identify the burst with the required probability. |

BPC selects distinct junctions. M1 and M2 allow multiple sensors at a junction, each with an independent probability of failure.

## Installation

The experiments use Python 3.9 and Gurobi 12.0.3 with a valid license. Install the Python dependencies from the repository root.

```sh
python -m pip install -r requirements.txt
```

The BPC benchmark also requires the C++17 solver. Build it once on the platform where you will run the experiments.

**Windows** (x64 Visual Studio Developer Command Prompt)

```bat
if not exist output mkdir output
cl /nologo /O2 /EHsc /std:c++17 /LD reliablewdn\pair_cover.cpp /Fooutput\pair_cover.obj /link /OUT:output\pair_cover.dll /IMPLIB:output\pair_cover.lib
```

**Linux**

```sh
mkdir -p output
g++ -O3 -std=c++17 -fPIC -shared reliablewdn/pair_cover.cpp -o output/pair_cover.so
```

## Network data

`data/networks/` contains the EPANET Net2 example and 18 Kentucky networks. Steven Hoagland deposited the Kentucky models in the University of Kentucky Water Distribution System Research Database under CC BY-NC 4.0. [Kentucky dataset](https://uknowledge.uky.edu/wdst/) · [Data license](https://creativecommons.org/licenses/by-nc/4.0/)

## Placement experiments

On Net2, enumerate the optimal two-sensor layouts for BPC, M1 and M2 and find the minimum number of sites that distinguish every resolvable burst pair. The layouts are saved in `results/net2.json`.

```sh
python scripts/generate_pressure.py net2
python scripts/net2_study.py
```

To compare all three models on KY 2, generate pressure signatures from `data/networks/ky2.inp` and solve the five-sensor placement problem. The reference setting uses a 10% sensor failure probability and a 90% reliability target.

```sh
python scripts/generate_pressure.py ky2
python scripts/placement_experiments.py main 2
python scripts/placement_experiments.py bpc 2
```

The run writes one file per model to `results/placement/`, ending in `_bpc.json`, `_m1.json` or `_certified.json` (M2). Each file lists the selected junctions in `sites`. To compare layouts, use `score.m2`, the number of burst locations reliably detected and identified by that layout.

To run the comparison across all 18 Kentucky networks and the sensitivity analysis on KY 2, use PowerShell.

```powershell
python scripts/generate_pressure.py
python scripts/placement_experiments.py main @(1..18)
python scripts/placement_experiments.py bpc @(1..18)
python scripts/placement_experiments.py curves 2
```

## Additional experiments

**Alternative layouts and burst sizes.** The shortlist study enumerates five-sensor layouts on 18 candidate junctions per network. The opening-size study evaluates the selected layouts when competing bursts can have reference discharges of 8, 10 or 12 L/s.

```powershell
python scripts/colocated_study.py
$nets = 1..18 | ForEach-Object { "ky$_" }
python scripts/generate_pressure.py --opening 8 @nets
python scripts/generate_pressure.py --opening 12 @nets
python scripts/opening_size_study.py
```

**Solver performance.** The timing runs compare exact methods on six shortlists and selected full networks. The cuts-only driver uses basic witness cuts. The greedy strengthening described in the timing appendix is available in `scripts/ky2_cut_ablation.py` for KY 2.

```powershell
python scripts/placement_experiments.py timing @(1..6)
python scripts/placement_experiments.py scale 3 5
python scripts/placement_experiments.py large-cuts 12 17
python scripts/placement_experiments.py large-direct 17
python scripts/placement_experiments.py large-direct 12 --direct-memory 18
```
