# Grover's Algorithm on Consumer Hardware

Grover's search implemented in Qiskit and run on the noiseless Aer statevector simulator.

## Files

| File | What it does |
|---|---|
| `grover.py` | Builds the Grover circuit: `groverCircuit(n, target, k)` |
| `experiments.py` | Every marked item, success vs iterations, query counts, circuit diagram |
| `scaling.py` | Qubit scaling test: memory limit and time limit on one machine |
| `plot_scaling.py` | Combines the scaling results from every machine into one figure and table |

## Setup

Requires Python 3.12 or newer.

```
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Run

**1. Grover experiments** (a few seconds, any machine):

```
python experiments.py
```

Saves `fig1_marked_items.png`, `fig2_iterations.png`, `fig_circuit.png` and CSVs of every number to `results/`.

**2. Qubit scaling** (run on each machine, with other apps closed):

```
python scaling.py --machine mac --mode memory --start 24
python scaling.py --machine mac --mode time
```

Use `--machine windows` on the Windows PC. Each command writes `scaling_<machine>_<mode>.csv`.

- `--mode memory` runs 1 Grover iteration per n to find the largest n whose state fits in RAM.
- `--mode time` runs the optimal number of iterations to find the largest n that finishes within the time limit (`--timeout`, default 600 s per n).

**3. Scaling figure** (after copying every `scaling_*.csv` into this folder):

```
python plot_scaling.py
```

Saves `fig3_scaling.png` and `table2_scaling.csv` to `results/`.
