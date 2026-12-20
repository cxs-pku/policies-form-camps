"""Extend a stratified sample of archived main trajectories to sweep 800.

The original dynamics are replayed with the same seed and configuration. The
first 401 saved states must match the archived main path bit for bit before the
continuation is accepted. This keeps the checkpoint reproducible while using
the existing heat-bath engine.
"""
import base64
import csv
import math
import time
from collections import defaultdict

import numpy as np

from simulation_v2 import OUT, WORK, SIZES, engine, out, read, write, unpack, measure

SAMPLE_NETWORKS = (0, 10, 20, 30, 40)
MAIN_PROPORTIONS = (0, 15, 30, 45)


def _acf_summary(values):
    values = np.asarray(values, dtype=float)
    count = len(values)
    mean = float(values.mean())
    centered = values - mean
    variance = float(centered @ centered / count)
    if variance == 0 or count < 4:
        return mean, float(np.sqrt(variance)), 0.0, 1.0, float(count)
    max_lag = min(count // 2, 80)
    correlations = []
    for lag in range(1, max_lag + 1):
        correlations.append(float(centered[:-lag] @ centered[lag:] /
                                  ((count - lag) * variance)))
    lag_one = correlations[0]
    integrated = 1.0
    for index in range(0, len(correlations) - 1, 2):
        pair_sum = correlations[index] + correlations[index + 1]
        if pair_sum <= 0:
            break
        integrated += 2 * pair_sum
    integrated = max(1.0, integrated)
    ess = min(float(count), count / integrated)
    return mean, float(np.sqrt(variance)), lag_one, integrated, ess


def _main_inputs():
    states = {}
    metadata = {}
    bounds = {}
    state_locations = {}
    for state_path in sorted((OUT / "main").glob("*_states_v2.csv")):
        pieces = state_path.name.split("_")
        n = int(pieces[0][1:])
        network_id = int(pieces[1][1:])
        part = pieces[2]
        network_path = state_path.with_name(state_path.name.replace("_states_", "_network_"))
        bounds_path = state_path.with_name(state_path.name.replace("_states_", "_bounds_"))
        part_metadata = {row["config"]: row for row in read(network_path)}
        part_bounds = {row["config"]: row for row in read(bounds_path)}
        for row in read(state_path):
            repeat = int(row["replicate"]) + (5 if part == "extra" else 0)
            key = (n, network_id, row["config"], repeat)
            states[key] = row
            metadata[n, network_id, row["config"]] = part_metadata[row["config"]]
            bounds[n, network_id, row["config"]] = part_bounds[row["config"]]
            state_locations[key] = state_path.name
    return states, metadata, bounds, state_locations


def _selected_rows(states, state_locations):
    selected = []
    for n in SIZES:
        for network_id in SAMPLE_NETWORKS:
            for pct in MAIN_PROPORTIONS:
                if pct == 0:
                    candidates = [("0_0", repeat) for repeat in (0, 1)]
                else:
                    candidates = [(f"{pct}_0", 0), (f"{pct}_1", 0)]
                for config, repeat in candidates:
                    key = (n, network_id, config, repeat)
                    if key not in states:
                        raise FileNotFoundError(f"Missing main trajectory {key}")
                    selected.append((key, states[key], state_locations[key]))
    if len(selected) != 120:
        raise AssertionError(f"Expected 120 extension tracks, found {len(selected)}")
    return selected


def _run_group(n, network_id, config, selected, metadata, bounds, executable):
    source = metadata[n, network_id, config]
    bound = bounds[n, network_id, config]
    edges = np.asarray([tuple(map(int, edge.split("-")))
                        for edge in source["edges"].split()], dtype=int)
    signs = np.ones(len(edges), dtype=np.int8)
    negative = source["negative_indices"].strip()
    if negative:
        signs[list(map(int, negative.split()))] = -1
    seeds = [int(item[1]["seed"]) for item in selected]
    n_edges = len(edges)
    input_lines = [
        " ".join(map(str, (n, n_edges, 800, 120000, 400, 0.5))),
        " ".join(map(str, edges[:, 0])),
        " ".join(map(str, edges[:, 1])),
        source["field"],
        " ".join(map(str, seeds)),
        " ".join((config, bound["solver_seed"],
                  "".join("+" if value > 0 else "-" for value in signs),
                  bound["lower"], bound["upper"], bound["witness"])),
    ]
    temp_prefix = WORK / f"extend_n{n}_r{network_id:02d}_{config}"
    input_path = temp_prefix.with_suffix(".in")
    state_path = temp_prefix.with_suffix(".states.csv")
    bounds_path = temp_prefix.with_suffix(".bounds.csv")
    input_path.write_text("\n".join(input_lines) + "\n", encoding="ascii")
    import subprocess
    started = time.perf_counter()
    subprocess.run([executable, input_path, state_path, bounds_path], check=True,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    elapsed = time.perf_counter() - started
    generated = read(state_path)
    if len(generated) != len(selected):
        raise AssertionError("Continuation engine returned the wrong number of paths")
    result = []
    for new, (_, old, _) in zip(generated, selected):
        if int(new["seed"]) != int(old["seed"]):
            raise AssertionError("Continuation changed a dynamics seed")
        history = unpack(new)
        original = unpack(old)
        if history.shape != (801, n) or not np.array_equal(history[:401], original):
            raise AssertionError("Replayed sweep 0-400 path differs from the saved archive")
        new["replicate"] = old["replicate"]
        new["n"] = str(n)
        new["network"] = str(network_id)
        result.append((new, old, history, edges, signs))
    for path in (input_path, state_path, bounds_path):
        path.unlink(missing_ok=True)
    return result, elapsed


def _trajectory_outputs(record_id, record, old, history, edges, signs, source_file):
    n = history.shape[1]
    pct, config_index = map(int, record["config"].split("_"))
    pair_count = n * (n - 1) / 2
    adoption = history.mean(axis=1)
    adopters = history.sum(axis=1)
    opposite = adopters * (n - adopters) / pair_count
    spins = 2 * history.astype(np.int8) - 1
    unsatisfied = np.mean(
        signs[None, :] * spins[:, edges[:, 0]] * spins[:, edges[:, 1]] < 0,
        axis=1,
    )
    series = {
        "adoption": adoption,
        "opposite_pair_share": opposite,
        "unsatisfied_tie_share": unsatisfied,
    }
    long_series = []
    running = []
    diagnostics = []
    for sweep in range(801):
        long_series.append({
            "trajectory_id": record_id, "n": n, "network": int(record["network"]),
            "negative_ties_pct": pct, "config": config_index,
            "replicate": int(record["replicate"]), "sweep": sweep,
            "adoption": float(adoption[sweep]),
            "opposite_pair_share": float(opposite[sweep]),
            "unsatisfied_tie_share": float(unsatisfied[sweep]),
        })
        if sweep >= 401:
            length = sweep - 400
            running.append({
                "trajectory_id": record_id, "n": n,
                "network": int(record["network"]),
                "negative_ties_pct": pct, "config": config_index,
                "replicate": int(record["replicate"]), "sweep": sweep,
                "window_start": 401,
                "adoption_running_mean": float(adoption[401:sweep + 1].mean()),
                "opposite_pair_share_running_mean": float(opposite[401:sweep + 1].mean()),
                "unsatisfied_tie_share_running_mean": float(unsatisfied[401:sweep + 1].mean()),
                "observations_in_running_mean": length,
            })
    windows = []
    for label, start, stop in (("201_400", 201, 401), ("601_800", 601, 801)):
        metrics = measure(history[start:stop], edges, signs)
        windows.append({
            "trajectory_id": record_id, "n": n,
            "network": int(record["network"]),
            "negative_ties_pct": pct, "config": config_index,
            "replicate": int(record["replicate"]), "window": label,
            "first_sweep": start, "last_sweep": stop - 1,
            "persistent_opposition": metrics["opposite"],
            "persistent_alignment": metrics["same"],
            "adoption": metrics["adoption"],
            "unsatisfied_tie_share": metrics["unsatisfied"],
            "source_state_file": source_file,
        })
        trace_slice = slice(start, stop)
        for name, values in series.items():
            mean, sd, lag_one, tau, ess = _acf_summary(values[trace_slice])
            diagnostics.append({
                "trajectory_id": record_id, "n": n,
                "network": int(record["network"]),
                "negative_ties_pct": pct, "config": config_index,
                "replicate": int(record["replicate"]), "window": label,
                "metric": name, "observations": stop - start,
                "mean": mean, "sd": sd, "lag1_autocorrelation": lag_one,
                "integrated_autocorrelation_time": tau,
                "effective_sample_size": ess,
            })
    return long_series, running, windows, diagnostics


def extend_matched(replay=False):
    started = time.perf_counter()
    executable = None if replay else engine()
    states, metadata, bounds, state_locations = _main_inputs()
    selected = _selected_rows(states, state_locations)
    grouped = defaultdict(list)
    selection_rows = []
    for key, source_row, source_file in selected:
        n, network_id, config, replicate = key
        grouped[n, network_id, config].append((key, source_row, source_file))
        selection_rows.append({
            "n": n, "network": network_id,
            "negative_ties_pct": int(config.split("_")[0]),
            "config": int(config.split("_")[1]), "replicate": replicate,
            "seed": source_row["seed"], "source_state_file": source_file,
            "source_sweep_count": source_row["sweeps"],
            "selection_rule": "five network IDs per size; two distinct sign configurations per nonzero fraction",
        })

    by_network = defaultdict(lambda: {
        "states": [], "network": [], "bounds": [], "metrics": [], "timing": []
    })
    all_series, all_running, all_windows, all_diagnostics = [], [], [], []
    for (n, network_id, config), items in sorted(grouped.items()):
        if replay:
            # Reuse the long histories, verifying the measured prefix without compiling C#.
            src = metadata[n, network_id, config]
            edges = np.asarray([tuple(map(int, z.split("-"))) for z in src["edges"].split()])
            signs = np.ones(len(edges), dtype=np.int8)
            signs[list(map(int, src["negative_indices"].split()))] = -1
            long_path = OUT / "extended" / f"n{n}_r{network_id:02d}_long_states_v2.csv"
            lookup = {(r["config"],int(r["replicate"])):r for r in read(long_path)}
            output, elapsed = [], 0
            for key, old, _ in items:
                record = lookup[config,key[3]]
                history = unpack(record)
                assert record["seed"] == old["seed"] and history.shape == (801,n)
                assert np.array_equal(history[:401],unpack(old))
                output.append((record,old,history,edges,signs))
        else:
            output, elapsed = _run_group(n, network_id, config, items, metadata, bounds, executable)
        netrow = metadata[n, network_id, config].copy()
        by_network[n, network_id]["network"].append(netrow)
        by_network[n, network_id]["bounds"].append(bounds[n, network_id, config].copy())
        by_network[n, network_id]["timing"].append({
            "n": n, "network": network_id, "config": config,
            "trajectories": len(items), "wall_seconds": elapsed,
        })
        for (new, old, history, edges, signs), (key, _, source_file) in zip(output, items):
            by_network[n, network_id]["states"].append(new)
            tail = history[401:801]
            midpoint = len(tail) // 2
            extended_metrics = measure(tail, edges, signs)
            extended_metrics.update(
                first_half=measure(tail[:midpoint], edges, signs)["opposite"],
                last_half=measure(tail[midpoint:], edges, signs)["opposite"],
            )
            by_network[n, network_id]["metrics"].append({
                "n": n, "network": network_id,
                "pct": new["config"].split("_")[0],
                "config": new["config"].split("_")[1],
                "replicate": int(new["replicate"]), "seed": new["seed"],
                **extended_metrics,
            })
            record_id = f"N{n}_R{network_id:02d}_P{config.split('_')[0]}_C{config.split('_')[1]}_K{key[3]:02d}"
            long_series, running, windows, diagnostics = _trajectory_outputs(
                record_id, new, old, history, edges, signs, source_file
            )
            all_series.extend(long_series)
            all_running.extend(running)
            all_windows.extend(windows)
            all_diagnostics.extend(diagnostics)

    for (n, network_id), records in sorted(by_network.items()):
        if replay: continue
        folder = OUT / "extended"
        folder.mkdir(parents=True, exist_ok=True)
        prefix = folder / f"n{n}_r{network_id:02d}_long"
        for key, suffix in (("states", "states"), ("network", "network"),
                            ("bounds", "bounds"), ("metrics", "metrics"),
                            ("timing", "timing")):
            write(prefix.with_name(prefix.name + f"_{suffix}_v2.csv"), records[key])

    write(out("long_sample"), selection_rows)
    write(out("long_timeseries"), all_series)
    write(out("long_running_means"), all_running)
    write(out("long_windows"), all_windows)
    write(out("long_diagnostics"), all_diagnostics)
    paired_windows = defaultdict(dict)
    for row in all_windows:
        paired_windows[row["trajectory_id"]].update({
            "n": row["n"], "negative_ties_pct": row["negative_ties_pct"],
            row["window"]: row["persistent_opposition"],
        })
    window_groups = defaultdict(list)
    for values in paired_windows.values():
        change = values["601_800"] - values["201_400"]
        window_groups[values["n"], values["negative_ties_pct"]].append(change)
    window_summary = []
    for (n, pct), changes in sorted(window_groups.items()):
        absolute = np.abs(changes)
        window_summary.append({
            "n": n, "negative_ties_pct": pct, "trajectories": len(changes),
            "mean_signed_change": float(np.mean(changes)),
            "median_absolute_change": float(np.median(absolute)),
            "q95_absolute_change": float(np.quantile(absolute, 0.95)),
            "maximum_absolute_change": float(np.max(absolute)),
        })
    write(out("long_window_summary"), window_summary)

    diagnostic_groups = defaultdict(list)
    for row in all_diagnostics:
        diagnostic_groups[row["metric"], row["window"]].append(row)
    diagnostic_summary = []
    for (metric, window), rows in sorted(diagnostic_groups.items()):
        ess = np.asarray([float(row["effective_sample_size"]) for row in rows])
        lag_one = np.asarray([float(row["lag1_autocorrelation"]) for row in rows])
        diagnostic_summary.append({
            "metric": metric, "window": window, "trajectories": len(rows),
            "median_lag1_autocorrelation": float(np.median(lag_one)),
            "median_effective_sample_size": float(np.median(ess)),
            "minimum_effective_sample_size": float(np.min(ess)),
            "maximum_effective_sample_size": float(np.max(ess)),
        })
    write(out("long_diagnostics_summary"), diagnostic_summary)
    if not replay:
        write(out("extended_timing"), [{
            "trajectories": len(selected), "network_ids_per_size": len(SAMPLE_NETWORKS),
            "continuation_start_sweep": 400, "continuation_end_sweep": 800,
            "replay_prefix_verified": 1, "wall_seconds": time.perf_counter() - started,
            "paths": len(grouped),
        }])
    print(f"Verified {len(selected)} matched trajectories to sweep 800.",
          flush=True)


if __name__ == "__main__":
    extend_matched()
