"""
Plot the qubit-scaling results from every machine together.

    python plot_scaling.py

Reads every scaling_<machine>_time.csv and scaling_<machine>_memory.csv in this
folder (copy the CSVs from both computers here first) and saves:

    results/fig3_scaling.png      memory needed and runtime vs number of qubits
    results/table2_scaling.csv    predicted vs actual qubit limits per machine
"""
import csv
import glob
import os
import statistics
from math import ceil, log2

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

OUT = "results"
SLOTS = ["#257de0", "#f47230", "#00b894"]       # one color per machine, in name order
INK, INK_2, GRID = "#191919", "#666666", "#e5e5e5"


def load(mode):
    data = {}
    for path in sorted(glob.glob(f"scaling_*_{mode}.csv")):
        with open(path) as f:
            rows = list(csv.DictReader(f))
        if rows:
            data[rows[0]["machine"]] = rows
    return data


def predicted_max_n(ram_gib):
    # largest n whose statevector (16 * 2**n bytes) is smaller than physical RAM,
    # since the OS and Python need some memory too
    return ceil(log2(ram_gib * 2 ** 30 / 16)) - 1


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelcolor=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    time_data, mem_data = load("time"), load("memory")
    machines = sorted(set(time_data) | set(mem_data))
    if not machines:
        print("no scaling_*.csv files found in this folder")
        return
    color = {m: SLOTS[i % len(SLOTS)] for i, m in enumerate(machines)}
    os.makedirs(OUT, exist_ok=True)

    fig, (ax_mem, ax_time) = plt.subplots(1, 2, figsize=(11, 4.2))

    # (a) memory: theory line, each machine's RAM, and what actually ran
    all_n = [int(r["n"]) for rows in mem_data.values() for r in rows] or [30]
    ns = list(range(22, max(all_n + [31]) + 1))
    ax_mem.plot(ns, [16 * 2 ** n / 2 ** 30 for n in ns], color=INK_2, linestyle="--",
                linewidth=1.2, label="theory: 16·2ⁿ bytes")
    for i, m in enumerate(machines):
        dx = (i - (len(machines) - 1) / 2) * 0.2      # nudge so machines don't hide each other
        rows = mem_data.get(m, []) or time_data.get(m, [])
        ram = rows[0].get("ram_gib") if rows else ""
        if ram:
            ax_mem.axhline(float(ram), color=color[m], linewidth=1, alpha=0.6)
            ax_mem.text(ns[0], float(ram) * 1.12, f"{m} RAM {float(ram):.0f} GiB",
                        color=INK, fontsize=8)
        ok = [r for r in mem_data.get(m, []) if r["status"] == "ok"]
        bad = [r for r in mem_data.get(m, []) if r["status"] != "ok"]
        ax_mem.plot([int(r["n"]) + dx for r in ok], [float(r["predicted_gib"]) for r in ok], "o",
                    color=color[m], markersize=8, markeredgecolor="white", label=f"{m}: ran")
        ax_mem.plot([int(r["n"]) + dx for r in bad], [float(r["predicted_gib"]) for r in bad], "x",
                    color=color[m], markersize=9, markeredgewidth=2, label=f"{m}: failed")
    ax_mem.set_yscale("log", base=2)
    ticks = [2 ** p for p in range(-4, 7, 2)]
    ax_mem.set_yticks(ticks, ["1/16", "1/4", "1", "4", "16", "64"])
    ax_mem.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax_mem.set_xlabel("qubits n")
    ax_mem.set_ylabel("statevector memory (GiB)")
    ax_mem.set_title("(a) Memory limit: one iteration (k = 1)", color=INK, fontsize=11)
    ax_mem.legend(frameon=False, fontsize=8, loc="lower right")
    style(ax_mem)

    # (b) runtime of a full Grover run vs n, with the 2^(1.5n) theory slope
    anchor = None
    for m in machines:
        ok = [r for r in time_data.get(m, []) if r["status"] == "ok"]
        if not ok:
            continue
        n_vals, t_vals = [int(r["n"]) for r in ok], [float(r["run_s"]) for r in ok]
        ax_time.plot(n_vals, t_vals, "o-", color=color[m], linewidth=2, markersize=6,
                     markeredgecolor="white", label=m)
        if anchor is None:
            anchor = (n_vals[-1], t_vals[-1])
    if anchor:
        n_ref = list(range(anchor[0] - 8, anchor[0] + 3))
        ax_time.plot(n_ref, [anchor[1] * 2 ** (1.5 * (n - anchor[0])) for n in n_ref],
                     color=INK_2, linestyle="--", linewidth=1.2, label="theory: ∝ 2^(1.5n)")
    ax_time.set_yscale("log", base=10)
    ax_time.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax_time.set_xlabel("qubits n")
    ax_time.set_ylabel("simulation time (s)")
    ax_time.set_title("(b) Time limit: full Grover run (optimal k)", color=INK, fontsize=11)
    ax_time.legend(frameon=False, fontsize=8, loc="upper left")
    style(ax_time)

    fig.suptitle("Grover on consumer hardware: how many qubits fit, and how many finish",
                 color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_scaling.png"), dpi=200)
    plt.close(fig)

    # table 2: predicted vs actual limits
    table = []
    for m in machines:
        any_rows = mem_data.get(m) or time_data.get(m)
        ram = any_rows[0].get("ram_gib", "")
        mem_ok = [int(r["n"]) for r in mem_data.get(m, []) if r["status"] == "ok"]
        time_ok = [r for r in time_data.get(m, []) if r["status"] == "ok"]
        # runtime growth per added qubit, over the 5 largest runs (small n is just overhead)
        t = [float(r["run_s"]) for r in time_ok][-6:]
        ratios = [b / a for a, b in zip(t, t[1:]) if a > 0]
        table.append({
            "machine": m,
            "os": any_rows[0].get("os", ""),
            "cores": any_rows[0].get("cores", ""),
            "ram_gib": ram,
            "predicted_max_n_memory": predicted_max_n(float(ram)) if ram else "",
            "measured_max_n_memory": max(mem_ok) if mem_ok else "",
            "measured_max_n_full_grover": int(time_ok[-1]["n"]) if time_ok else "",
            "time_at_max_n_s": time_ok[-1]["run_s"] if time_ok else "",
            "growth_per_qubit": round(statistics.median(ratios), 2) if ratios else "",
            "predicted_growth_per_qubit": round(2 ** 1.5, 2),
        })
    with open(os.path.join(OUT, "table2_scaling.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)

    for row in table:
        print(f"\n{row['machine']} ({row['ram_gib']} GiB RAM, {row['cores']} cores)")
        print(f"  memory limit:   predicted n = {row['predicted_max_n_memory']}, "
              f"largest that ran = {row['measured_max_n_memory']}")
        print(f"  full Grover:    largest that finished = {row['measured_max_n_full_grover']} "
              f"({row['time_at_max_n_s']} s)")
        print(f"  time per qubit: x{row['growth_per_qubit']} measured, "
              f"x{row['predicted_growth_per_qubit']} predicted")
    print(f"\nsaved {OUT}/fig3_scaling.png and {OUT}/table2_scaling.csv")


if __name__ == "__main__":
    main()
