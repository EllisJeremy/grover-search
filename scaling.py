"""
Qubit scaling test: how many qubits can this machine actually simulate?

    python3 scaling.py --machine mac --mode memory
    python3 scaling.py --machine mac --mode time

--mode memory  runs 1 Grover iteration per n, to find the memory ceiling
--mode time    runs the optimal number of iterations, to find the time ceiling

Each n runs in its own process, so a timeout or out-of-memory error only
ends that run, and every finished row is already saved to the CSV.
"""
import argparse
import csv
import json
import os
import platform
import random
import subprocess
import sys
from time import perf_counter


def worker(n, mode, shots):
    from qiskit import transpile
    from qiskit_aer import AerSimulator

    from grover import groverCircuit, optimal_k

    target = random.Random(n).randrange(2 ** n)
    k = 1 if mode == "memory" else optimal_k(n)

    start = perf_counter()
    sim = AerSimulator(method="statevector")
    qc = transpile(groverCircuit(n, target, k), sim)
    built = perf_counter()
    counts = sim.run(qc, shots=shots, seed_simulator=n).result().get_counts()
    done = perf_counter()

    print(json.dumps({
        "k": k,
        "build_s": round(built - start, 4),
        "run_s": round(done - built, 4),
        "p_success": counts.get(format(target, f"0{n}b"), 0) / shots,
    }))


def machineInfo():
    info = {"os": platform.platform(), "cpu": platform.processor() or platform.machine(),
            "cores": os.cpu_count()}
    try:
        import psutil
        info["ram_gib"] = round(psutil.virtual_memory().total / 2 ** 30, 1)
    except ImportError:
        info["ram_gib"] = ""
    return info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--machine", help="label for this computer, e.g. mac or windows")
    p.add_argument("--mode", choices=["time", "memory"], default="time")
    p.add_argument("--start", type=int, default=2)
    p.add_argument("--stop", type=int, default=34)
    p.add_argument("--timeout", type=float, default=600, help="seconds allowed per n")
    p.add_argument("--shots", type=int, default=1024)
    p.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = p.parse_args()

    if args.worker is not None:
        worker(args.worker, args.mode, args.shots)
        return
    if not args.machine:
        p.error("--machine is required")

    info = machineInfo()
    print(info)
    out = f"scaling_{args.machine}_{args.mode}.csv"
    fields = ["machine", "mode", "n", "predicted_gib", "k", "build_s", "run_s",
              "p_success", "status", *info]

    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for n in range(args.start, args.stop + 1):
            row = {"machine": args.machine, "mode": args.mode, "n": n,
                   "predicted_gib": 16 * 2 ** n / 2 ** 30, **info}
            cmd = [sys.executable, os.path.abspath(__file__), "--worker", str(n),
                   "--mode", args.mode, "--shots", str(args.shots)]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
            except subprocess.TimeoutExpired:
                row["status"] = "timeout"
            else:
                if proc.returncode == 0:
                    row.update(json.loads(proc.stdout.strip().splitlines()[-1]))
                    row["status"] = "ok"
                else:
                    err = (proc.stderr.strip().splitlines() or ["crashed"])[-1]
                    row["status"] = f"error: {err}"

            writer.writerow(row)
            f.flush()
            print(f"n={n:>2}  {row['status']:<8} run={row.get('run_s', '-')}s  "
                  f"p={row.get('p_success', '-')}")
            if row["status"] != "ok":
                break

    print(f"saved {out}")


if __name__ == "__main__":
    main()
