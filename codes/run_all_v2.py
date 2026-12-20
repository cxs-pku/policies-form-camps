"""Draw supplied figures, rebuild policy panels, or rerun the model."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import time
from simulation_v2 import OUT, main_run, pilot, sensitivity_run, density_pilot, density_run
from verify_v2 import archive, native_check
from extend_matched_v2 import extend_matched
from analysis_v2 import analysis
from additional_v2 import expand
from resimulate_v2 import rerun as resimulate, audit as audit_resimulation
from fresh_graphs_v2 import simulate as new_graphs, summarize as replication
from figure4_audit_v2 import diagnose
from dual_bounds_v2 import dual_bounds
from comparison_v2 import checks as compare
from replicas_v2 import run as replicas
from panel_checks_v2 import evaluate as panels
from pair_statistics_v2 import pair_statistics
from benchmark_v2 import benchmarks
from evolution_v2 import evolution
from empirical_v2 import empirical
from ai_policy_case_v2 import ai_policy_case
from figure_data_v2 import prepare
from figures_v2 import figures
from simulation_figures_v2 import simulation_figures
from validate_v2 import validate
from tables_v2 import write_table_csvs
from figure_style_v2 import FILES


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    choices = ("draw", "empirical", "all")
    parser.add_argument("stage", choices=choices)
    parser.add_argument("figure", nargs="*", help="Figure IDs for draw, for example 05 A4")
    args = parser.parse_args()
    stage = args.stage
    if args.figure and (stage != "draw" or any(i not in FILES for i in args.figure)):
        parser.error("Only draw accepts figure IDs. Use 01 to 10 or A1 to A4.")
    if not __debug__:
        raise RuntimeError("Validation needs assertions. Run Python without -O.")

    def normalize():
        from normalize_main_v2 import normalize_main_history
        normalize_main_history()

    def draw():
        figures(args.figure or None)
        simulation_figures(args.figure or None)

    actions = {
        "pilot": pilot,
        "main": main_run,
        "extend": extend_matched,
        "density-pilot": density_pilot,
        "density": density_run,
        "sensitivity": sensitivity_run,
        "normalize": normalize,
        "expand": expand,
        "resimulate": resimulate,
        "dual": lambda: dual_bounds(fresh=True),
        "certify": dual_bounds,
        "fresh-graphs": lambda: (new_graphs(), replication()),
        "replication": replication,
        "diagnose": diagnose,
        "compare": compare,
        "replicas": replicas,
        "panels": panels,
        "empirical": lambda: (empirical(), ai_policy_case()),
        "statistics": analysis,
        "pairs": pair_statistics,
        "benchmarks": benchmarks,
        "evolution": evolution,
        "draw": draw,
        "figures": lambda: (prepare(), draw()),
        "tables": write_table_csvs,
        "check": lambda: (diagnose(), validate()),
        "native": native_check,
        "replay": lambda: (archive(True), extend_matched(replay=True), audit_resimulation()),
    }
    replay_stages = [
        "replay", "statistics", "certify", "compare", "replication", "empirical",
        "panels", "pairs", "benchmarks", "replicas", "evolution", "figures", "tables",
    ]
    stages = {
        "all": [
            "pilot", "main", "extend", "density-pilot", "density", "sensitivity", "expand",
            "native", "resimulate", "dual",
            *["fresh-graphs" if key == "replication" else key for key in replay_stages],
            "check",
        ],
    }.get(stage, [stage])
    OUT.mkdir(exist_ok=True)
    for key in stages:
        start = time.perf_counter()
        actions[key]()
        print(f"{key}    {time.perf_counter() - start:.3f} s", flush=True)


if __name__ == "__main__":
    run()
