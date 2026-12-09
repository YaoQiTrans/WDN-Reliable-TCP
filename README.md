# Reliable placement of pressure sensors for burst identification in water distribution networks

This repository contains the Python code and EPANET input files for comparing three ways to place pressure sensors under a fixed installation budget.

| Model | Placement objective |
| --- | --- |
| BPC — Budgeted pair coverage | Maximize the number of burst pairs distinguishable when all sensors report, following Eq. (6) of [Xing et al. (2022)](https://doi.org/10.1016/j.aei.2021.101484). |
| M1 — Reliable detection | Maximize the number of burst locations where detection meets the reliability target and the complete readings uniquely identify the location. |
| M2 — Reliable detection and identification | Maximize the number of burst locations where the available readings both detect and uniquely identify the burst with the required probability. |

BPC selects distinct junctions. M1 and M2 allow multiple sensors at a junction, each of which can fail independently.

## Installation and data

The experiments use Python 3.9 and Gurobi 12.0.3. Install the dependencies from the repository root. The Kentucky optimization runs require a Gurobi license.

```sh
python -m pip install -r requirements.txt
```

`data/networks/` contains EPANET Example Network 2 (Net2) and the 18 Kentucky networks. The Kentucky models were deposited by Steven Hoagland under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See the [Kentucky dataset](https://uknowledge.uky.edu/wdst/) and the database description by [Jolly et al. (2014)](https://doi.org/10.1061/%28ASCE%29WR.1943-5452.0000352).

## Running the experiments

To reproduce the Net2 example, generate its pressure readings and enumerate every two-sensor layout. The optimal layouts for each model are saved in `results/net2.json`.

```sh
python scripts/generate_pressure.py net2
python scripts/net2_study.py
```

For the Kentucky experiments, first generate the reference pressure readings. The placement comparison uses 20 sensors, a 10% failure probability per sensor, and a 90% reliability target.

```sh
python scripts/generate_pressure.py
python scripts/full_observability.py
python scripts/placement_experiments.py main
python scripts/placement_experiments.py bpc
python scripts/placement_experiments.py curves 2
python scripts/placement_experiments.py benchmark
```

- `full_observability.py` finds the fewest working sensors needed to identify every burst location distinguishable with all candidate sites.
- `main` solves M1 and M2, and `bpc` solves pair coverage on KY 1–18. Append a network number to run a single case, for example `main 2`. Each placement record includes the selected junctions (`sites`), the number of locations meeting the joint target (`score.m2`) when a layout was found, and the solver status and bound.
- `curves 2` varies the sensor budget, failure probability and reliability target on KY 2.
- `benchmark` compares the direct MILP, cuts without sensor-count rules, and the full algorithm on KY 1–10. Each method uses ten sensors, one solver thread, a one-hour optimization limit and a 12 GB memory limit.

To evaluate the fixed M1 and M2 layouts when competing bursts can have reference discharges of 8, 10 or 12 L/s, run the following after `main`.

```sh
python scripts/generate_pressure.py --opening 8
python scripts/generate_pressure.py --opening 12
python scripts/opening_size_study.py
```
