"""Restore main archives to sweeps 0–400 and rebuild their time-series tables."""
import base64
import csv
import os
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from simulation_v2 import OUT, read, write, unpack

MAIN = OUT / "main"


def _replace_csv(path, records, fields=None):
    records = list(records)
    if not records:
        raise ValueError(f"No records to write to {path}")
    fields = fields or list(records[0])
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    os.replace(temporary, path)


def _trim_history_file(path):
    records = read(path)
    if not records:
        raise ValueError(f"Empty state archive {path.name}")
    sweeps = {int(record["sweeps"]) for record in records}
    if len(sweeps) != 1 or next(iter(sweeps)) not in (400, 600):
        raise ValueError(f"Unexpected sweep count in {path.name}: {sorted(sweeps)}")
    current = next(iter(sweeps))
    had_extension_seed = "extension_seed" in records[0]
    n = int(records[0]["n"])
    stride = (n + 7) // 8
    keep_bytes = 401 * stride
    for record in records:
        packed = base64.b64decode(record["states"], validate=True)
        if len(packed) != (current + 1) * stride:
            raise ValueError(f"Packed history length is invalid in {path.name}")
        record["states"] = base64.b64encode(packed[:keep_bytes]).decode("ascii")
        record["sweeps"] = "400"
        record.pop("extension_seed", None)
    fields = [field for field in records[0] if field != "extension_seed"]
    if current == 600 or had_extension_seed:
        _replace_csv(path, records, fields)
    return len(records), current


def _time_series_from_states(state_path):
    network_path = state_path.with_name(state_path.name.replace("_states_", "_network_"))
    network_rows = read(network_path)
    if not network_rows:
        raise ValueError(f"Missing network metadata for {state_path.name}")
    first = network_rows[0]
    n = int(first["n"])
    network = int(first["network"])
    edges = np.asarray([tuple(map(int, item.split("-")))
                        for item in first["edges"].split()], dtype=int)
    signs = {}
    for row in network_rows:
        negative = set(map(int, row["negative_indices"].split())) if row["negative_indices"].strip() else set()
        sign = np.ones(len(edges), dtype=np.int8)
        if negative:
            sign[list(negative)] = -1
        signs[row["config"]] = sign

    sums = defaultdict(lambda: np.zeros((401, 3), dtype=float))
    counts = defaultdict(int)
    for row in read(state_path):
        history = unpack(row).astype(np.int8)
        if history.shape != (401, n):
            raise ValueError(f"Expected 401 states in {state_path.name}")
        pct = int(row["config"].split("_")[0])
        sign = signs[row["config"]]
        adopters = history.sum(axis=1)
        spins = 2 * history - 1
        unsatisfied = np.mean(sign * spins[:, edges[:, 0]] * spins[:, edges[:, 1]] < 0, axis=1)
        values = sums[pct]
        values[:, 0] += adopters / n
        values[:, 1] += adopters * (n - adopters) / (n * (n - 1) / 2)
        values[:, 2] += unsatisfied
        counts[pct] += 1

    rows = []
    for pct in sorted(sums):
        for sweep in range(401):
            adoption, opposite, unsatisfied = sums[pct][sweep] / counts[pct]
            rows.append({"n": n, "network": network, "pct": pct, "sweep": sweep,
                         "trajectory_count": counts[pct], "adoption": adoption,
                         "opposite_pairs": opposite, "unsatisfied": unsatisfied})
    path = state_path.with_name(state_path.name.replace("_states_", "_timeseries_"))
    _replace_csv(path, rows)


def _trim_time_series(path):
    records = read(path)
    if not records:
        raise ValueError(f"Empty time-series archive {path.name}")
    kept = []
    for record in records:
        sweep = int(record["sweep"])
        if sweep <= 400:
            record["final_window"] = int(201 <= sweep <= 400)
            kept.append(record)
    if len(kept) != 401 * len({int(row["pct"]) for row in kept}):
        raise ValueError(f"Time-series rows are incomplete in {path.name}")
    _replace_csv(path, kept)


def _aggregate_series(files):
    totals = defaultdict(lambda: [0, 0.0, 0.0, 0.0])
    for state_path in files:
        series_path = state_path.with_name(state_path.name.replace("_states_", "_timeseries_"))
        for record in read(series_path):
            key = (int(record["n"]), int(record["network"]),
                   int(record["pct"]), int(record["sweep"]))
            count = int(record["trajectory_count"])
            values = totals[key]
            values[0] += count
            values[1] += count * float(record["adoption"])
            values[2] += count * float(record["opposite_pairs"])
            values[3] += count * float(record["unsatisfied"])

    network_rows = []
    for (n, network, pct, sweep), values in sorted(totals.items()):
        count = values[0]
        network_rows.append({"n": n, "network": network, "pct": pct, "sweep": sweep,
                             "trajectory_count": count, "final_window": int(201 <= sweep <= 400),
                             "adoption": values[1] / count,
                             "opposite_pairs": values[2] / count,
                             "unsatisfied": values[3] / count})
    write(OUT / "main_timeseries_network_v2.csv", network_rows)

    grouped = defaultdict(list)
    for record in network_rows:
        for metric in ("adoption", "opposite_pairs", "unsatisfied"):
            grouped[(record["n"], record["pct"], record["sweep"], metric)].append(float(record[metric]))
    summary = []
    for (n, pct, sweep, metric), values in sorted(grouped.items()):
        ordered = np.sort(values)
        summary.append({"n": n, "pct": pct, "sweep": sweep, "metric": metric,
                        "final_window": int(201 <= sweep <= 400), "networks": len(values),
                        "mean": float(np.mean(ordered)), "median": float(np.quantile(ordered, .5)),
                        "q025": float(np.quantile(ordered, .025)),
                        "q975": float(np.quantile(ordered, .975))})
    write(OUT / "main_timeseries_v2.csv", summary)
    return len(network_rows), len(summary)


def normalize_main_history():
    started = perf_counter()
    state_files = sorted(MAIN.glob("*_states_v2.csv"))
    if len(state_files) != 180:
        raise ValueError(f"Expected 180 main state files, found {len(state_files)}")
    trajectory_count = 0
    compacted_files = 0
    for state_path in state_files:
        count, original_sweeps = _trim_history_file(state_path)
        trajectory_count += count
        compacted_files += int(original_sweeps == 600)
        series_path = state_path.with_name(state_path.name.replace("_states_", "_timeseries_"))
        if not series_path.exists():
            _time_series_from_states(state_path)
        _trim_time_series(series_path)
    if trajectory_count != 46500:
        raise ValueError(f"Expected 46,500 main trajectories, found {trajectory_count}")
    network_rows, summary_rows = _aggregate_series(state_files)
    write(OUT / "window_selection_v2.csv", [{
        "main_sweeps": "0-400", "measurement_sweeps": "201-400",
        "continuation_sweeps": "401-800",
        "comparison_windows": "201-400,601-800", "main_trajectories": trajectory_count,
        "compacted_state_files": compacted_files, "network_series_rows": network_rows,
        "summary_series_rows": summary_rows, "wall_seconds": perf_counter() - started
    }])
    print(f"Main histories now cover sweeps 0-400. {trajectory_count:,} trajectories, "
          f"{compacted_files} files compacted.", flush=True)


if __name__ == "__main__":
    normalize_main_history()
