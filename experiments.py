"""
Grover experiments on the noiseless simulator: everything except qubit scaling.

    python experiments.py

1. every marked item for n = 2 and n = 3 at the optimal k      -> fig1_marked_items.png
2. success probability vs number of iterations k               -> fig2_iterations.png
3. classical vs quantum query counts                           -> table1_queries.csv
4. circuit diagram (one iteration, n = 3, target 101)          -> fig_circuit.png

Every number is also saved as a CSV in results/, and the measured vs theory
comparison is printed so it can go straight into the report.
"""
import csv
import os
from math import asin, pi, sin, sqrt

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator

from grover import diffuser, groverCircuit, optimal_k, oracle

SHOTS = 8192
SEED = 4134
OUT = "results"
SWEEP_K = range(0, 9)
SWEEP_TARGET = {2: 0b10, 3: 0b101}      # any target works, the theory is the same

# colors: categorical slots 1 and 2, neutral ink for text and theory
COLOR = {2: "#257de0", 3: "#f47230"}
INK, INK_2, GRID = "#191919", "#666666", "#e5e5e5"

sim = AerSimulator(method="statevector")
rng = np.random.default_rng(SEED)     # a fresh, reproducible seed for every run


def theory_p(n, k):
    # P(success) after k iterations = sin^2((2k+1) theta), sin(theta) = 1/sqrt(N)
    theta = asin(1 / sqrt(2 ** n))
    return sin((2 * k + 1) * theta) ** 2


def std_error(p, shots=SHOTS):
    # sampling error of a measured probability from a finite number of shots
    return sqrt(p * (1 - p) / shots)


def measure_p(n, target, k):
    qc = transpile(groverCircuit(n, target, k), sim)
    counts = sim.run(qc, shots=SHOTS, seed_simulator=int(rng.integers(2 ** 31))).result().get_counts()
    return counts.get(format(target, f"0{n}b"), 0) / SHOTS


def save_csv(name, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelcolor=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


# 1. every marked item ---------------------------------------------------------

def marked_items():
    rows = []
    for n in (2, 3):
        k = optimal_k(n)
        p_theory = theory_p(n, k)
        for target in range(2 ** n):
            p = measure_p(n, target, k)
            diff = p - p_theory
            rows.append({
                "n": n, "target": format(target, f"0{n}b"), "k": k,
                "measured": p, "theory": round(p_theory, 6),
                "difference": round(diff, 6), "std_error": round(std_error(p_theory), 6),
                # with p = 1 there is no sampling error, so any difference would be a bug
                "within_2se": abs(diff) <= 2 * std_error(p_theory) + 1e-12,
            })
    save_csv("marked_items.csv", rows)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True,
                             gridspec_kw={"width_ratios": [4, 8]})
    for ax, n in zip(axes, (2, 3)):
        data = [r for r in rows if r["n"] == n]
        x = np.arange(len(data))
        p = np.array([r["measured"] for r in data])
        err = np.array([std_error(v) for v in p])
        p_theory = data[0]["theory"]

        ax.axhline(p_theory, color=INK_2, linestyle="--", linewidth=1.2, zorder=1)
        ax.text(len(data) - 0.5, p_theory + 0.004, f"theory {p_theory:.3f}",
                ha="right", va="bottom", color=INK_2, fontsize=9)
        ax.errorbar(x, p, yerr=err, fmt="o", color=COLOR[n], markersize=7,
                    capsize=3, elinewidth=1.2, markeredgecolor="white", zorder=2)
        ax.set_xticks(x, [r["target"] for r in data], fontfamily="monospace")
        ax.set_title(f"n = {n} qubits, k = {data[0]['k']}", color=INK, fontsize=11)
        ax.set_xlabel("marked item")
        ax.set_xlim(-0.6, len(data) - 0.4)
        style(ax)

    axes[0].set_ylabel("P(measure marked item)")
    axes[0].set_ylim(0.90, 1.02)
    fig.suptitle(f"Success probability for every marked item ({SHOTS} shots, error bars ±1 SE)",
                 color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_marked_items.png"), dpi=200)
    plt.close(fig)

    print("\n1. Every marked item (optimal k)")
    for r in rows:
        print(f"   n={r['n']} target={r['target']}  measured={r['measured']:.4f}  "
              f"theory={r['theory']:.4f}  diff={r['difference']:+.4f}  "
              f"within 2 SE: {r['within_2se']}")


# 2. success probability vs iterations -----------------------------------------

def iteration_sweep():
    rows = []
    for n in (2, 3):
        for k in SWEEP_K:
            p = measure_p(n, SWEEP_TARGET[n], k)
            rows.append({"n": n, "target": format(SWEEP_TARGET[n], f"0{n}b"), "k": k,
                         "measured": p, "theory": round(theory_p(n, k), 6),
                         "difference": round(p - theory_p(n, k), 6)})
    save_csv("iterations.csv", rows)

    fig, ax = plt.subplots(figsize=(8, 4))
    k_smooth = np.linspace(0, max(SWEEP_K), 400)
    for n in (2, 3):
        theta = asin(1 / sqrt(2 ** n))
        ax.plot(k_smooth, np.sin((2 * k_smooth + 1) * theta) ** 2, color=COLOR[n],
                linewidth=1.5, linestyle="--", alpha=0.8)
        data = [r for r in rows if r["n"] == n]
        p = np.array([r["measured"] for r in data])
        ax.errorbar([r["k"] for r in data], p, yerr=[std_error(v) for v in p], fmt="o",
                    color=COLOR[n], markersize=8, capsize=3, markeredgecolor="white",
                    label=f"n = {n} (N = {2 ** n}), target {data[0]['target']}")

    ax.plot([], [], color=INK_2, linestyle="--", label="theory: sin²((2k+1)θ)")
    ax.set_xticks(list(SWEEP_K))
    ax.set_xlabel("Grover iterations k")
    ax.set_ylabel("P(measure marked item)")
    ax.set_ylim(-0.03, 1.08)
    ax.set_title("Success probability vs number of iterations (dots = measured, ±1 SE)",
                 color=INK, fontsize=12)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_iterations.png"), dpi=200)
    plt.close(fig)

    print("\n2. Success probability vs iterations")
    for r in rows:
        print(f"   n={r['n']} k={r['k']}  measured={r['measured']:.4f}  "
              f"theory={r['theory']:.4f}  diff={r['difference']:+.4f}")


# 3. query counts --------------------------------------------------------------

def classical_queries(N, target):
    # check items in order until we find the target; every check is one query
    queries = 0
    for i in range(N):
        queries += 1
        if i == target:
            return queries


def query_counts():
    rows = []
    for n in range(2, 11):
        N = 2 ** n
        counts = [classical_queries(N, t) for t in range(N)]
        k = optimal_k(n)
        rows.append({
            "n": n, "N": N,
            "classical_avg": sum(counts) / N,      # = (N + 1) / 2
            "classical_worst": max(counts),        # = N
            "grover_queries": k,                   # one oracle call per iteration
            "grover_success": round(theory_p(n, k), 4),
        })
    save_csv("table1_queries.csv", rows)

    print("\n3. Query counts (classical average over every target vs Grover)")
    print("   n     N   classical avg   classical worst   Grover   Grover P(success)")
    for r in rows:
        print(f"   {r['n']:<2} {r['N']:>5}   {r['classical_avg']:>13.1f}   "
              f"{r['classical_worst']:>15}   {r['grover_queries']:>6}   {r['grover_success']:>17.4f}")


# 4. circuit diagram -----------------------------------------------------------

def circuit_diagram():
    # same gates as groverCircuit(3, 0b101, k=1), with labelled barriers between the steps
    qc = QuantumCircuit(3)
    qc.h(range(3))
    qc.barrier(label="superposition")
    oracle(qc, 3, 0b101)
    qc.barrier(label="oracle")
    diffuser(qc, 3)
    qc.barrier(label="diffuser")
    qc.measure_all(add_bits=True)
    path = os.path.join(OUT, "fig_circuit.png")
    try:
        qc.draw("mpl", fold=-1, filename=path)
        print(f"\n4. Circuit diagram saved to {path}")
    except Exception as e:      # the mpl drawer needs pylatexenc
        with open(os.path.join(OUT, "fig_circuit.txt"), "w") as f:
            f.write(str(qc.draw("text", fold=-1)))
        print(f"\n4. Could not draw with matplotlib ({e}); saved a text diagram instead")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    marked_items()
    iteration_sweep()
    query_counts()
    circuit_diagram()
    print(f"\nAll results saved in {OUT}/")
