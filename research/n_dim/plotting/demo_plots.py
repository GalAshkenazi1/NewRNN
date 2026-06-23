"""
Demo script: exercises every plot type in plotting.py / fitting.py against
the completed 5x5x5 sweep in OLDER_RESULTS/second demo/results.

For each figure produced, prints the equivalent CLI command before calling
the corresponding Python function directly. Output goes to
research/n_dim/OLDER_RESULTS/second demo/plots_demo/.

Usage (from repo root):
    python research/n_dim/src/demo_plots.py
"""

from pathlib import Path

import plotting
import fitting

SCRIPT_DIR  = Path(__file__).resolve().parent
INPUT_DIR   = str(SCRIPT_DIR.parent / "archive" / "second demo" / "results")
OUTPUT_DIR  = str(SCRIPT_DIR.parent / "archive" / "second demo" / "plots_demo")


def banner(cli_cmd: str) -> None:
    print()
    print(f"$ {cli_cmd}")


def main() -> None:
    df = plotting.load_results(INPUT_DIR)
    df_by_seed = plotting.load_results_by_seed(INPUT_DIR)
    print(f"Loaded {len(df)} conditions from {INPUT_DIR}")

    cli_input  = f'-i "{INPUT_DIR}"'
    cli_output = f'-o "{OUTPUT_DIR}"'

    # --- by-gratio ---------------------------------------------------------
    banner(f"python plotting.py by-gratio {cli_input} {cli_output}")
    plotting.plot_by_gratio(df, OUTPUT_DIR)

    banner(f"python plotting.py by-gratio {cli_input} {cli_output} --per-realization")
    plotting.plot_by_gratio(df, OUTPUT_DIR, df_by_seed=df_by_seed, per_realization=True)

    # --- by-metric -----------------------------------------------------------
    banner(f"python plotting.py by-metric {cli_input} {cli_output}")
    plotting.plot_by_metric(df, OUTPUT_DIR)

    banner(f"python plotting.py by-metric {cli_input} {cli_output} --fixate-y")
    plotting.plot_by_metric(df, OUTPUT_DIR, fixate_y=True)

    banner(f"python plotting.py by-metric {cli_input} {cli_output} --per-realization")
    plotting.plot_by_metric(df, OUTPUT_DIR, df_by_seed=df_by_seed, per_realization=True)

    # --- by-alpha ------------------------------------------------------------
    banner(f"python plotting.py by-alpha {cli_input} {cli_output}")
    plotting.plot_by_alpha(df, OUTPUT_DIR)

    banner(f"python plotting.py by-alpha {cli_input} {cli_output} --per-realization")
    plotting.plot_by_alpha(df, OUTPUT_DIR, df_by_seed=df_by_seed, per_realization=True)

    # --- surface (3D alpha-g_ratio sheet) -------------------------------------
    banner(f"python plotting.py surface {cli_input} {cli_output}")
    plotting.plot_surface_by_metric(df, OUTPUT_DIR)

    # --- power-law fits (one per metric) -------------------------------------
    for metric in plotting.METRICS:
        banner(f"python fitting.py --metric {metric} {cli_input} {cli_output}")
        fitting.run_powerlaw_analysis(df, metric, OUTPUT_DIR)

    print()
    print(f"Done. Figures written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
