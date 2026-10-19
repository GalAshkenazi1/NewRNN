"""
plot.py — Plot subsampling metric curves from results CSV.

One figure per g_ratio. Each figure has 4 subplots (pr [log y], pr [linear], explained_var, log_log_slope).
X-axis: M (subset size). Lines: one per alpha, shaded ±1 std across seeds.
Dashed horizontal: full-N reference value.

Usage:
    python3 research/subsampling/src/plot.py \\
        --results    data/sweep_july2/results.csv \\
        --output-dir data/sweep_july2/plots/
"""

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

METRICS = [
    ("pr",             "Participation ratio (log scale)", False, "log"),
    ("pr",             "Participation ratio",             False, "linear"),
    ("explained_var",  "Number of SVCs capturing 90% of reliable shared variance", False, "linear"),
    ("log_log_slope",  "SVCA log-log slope",              True,  "linear"),
]

ALPHA_COLORS = {
    1.0:  "#d7191c",
    1.25: "#fdae61",
    1.5:  "#2c7bb6",
    1.75: "#abd9e9",
    2.0:  "#1a9641",
}

# Labels use the NOMINAL gain ratio only. The transition is not validated to sit at the nominal
# g/g* = 1 (g* is a theoretical estimate), so we avoid "Subcritical/Critical/Supercritical" here
# until the regime is established per realization (SVCA-6).
G_RATIO_LABELS = {
    0.9:  "nominal g/g* = 0.90",
    0.95: "nominal g/g* = 0.95",
    0.98: "nominal g/g* = 0.98",
    1.0:  "nominal g/g* = 1.00",
    1.02: "nominal g/g* = 1.02",
    1.05: "nominal g/g* = 1.05",
    1.1:  "nominal g/g* = 1.10",
}


def parse_args():
    p = argparse.ArgumentParser(description="Plot subsampling metric curves.")
    p.add_argument("--results",     required=True, help="Path to results.csv")
    p.add_argument("--output-dir",  required=True, help="Directory for output figures")
    p.add_argument("--dpi",         type=int, default=150)
    return p.parse_args()


def plot_one_gratio(df_g, g_ratio, output_dir, dpi):
    alphas = sorted(df_g["alpha"].unique())
    n_metrics = len(METRICS)

    fig, axes = plt.subplots(1, n_metrics, figsize=(5 * n_metrics, 6), sharey=False)
    fig.suptitle(G_RATIO_LABELS.get(g_ratio, f"g_ratio = {g_ratio:.2f}"), fontsize=13)

    for ax, (metric, ylabel, invert_y, yscale) in zip(axes, METRICS):
        for alpha in alphas:
            color = ALPHA_COLORS.get(alpha, "gray")
            df_a  = df_g[df_g["alpha"] == alpha].copy()

            # Aggregate across seeds: mean and std of the per-seed means
            agg = df_a.groupby("M")[f"{metric}_mean"].agg(["mean", "std"]).reset_index()
            M   = agg["M"].values
            mu  = agg["mean"].values
            sd  = agg["std"].values

            ax.plot(M, mu, color=color, linewidth=2, label=f"α = {alpha}")
            ax.fill_between(M, mu - sd, mu + sd, color=color, alpha=0.15)

            # Full-N reference (same for all seeds — take the median across seeds)
            full_vals = df_a.groupby("seed")[f"full_{metric}"].first()
            if full_vals.notna().any():
                full_median = full_vals.median()
                ax.axhline(full_median, color=color, linewidth=1.2,
                           linestyle="--", alpha=0.7)

        ax.set_xlabel("M (neurons recorded)", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_yscale(yscale)
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
        if invert_y:
            ax.invert_yaxis()
        ax.legend(fontsize=9, framealpha=0.8)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()

    fname = f"gratio_{g_ratio:.2f}.png".replace(".", "_") + ".png"
    fname = f"gratio_{g_ratio:.2f}.png"
    out_path = os.path.join(output_dir, fname)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    df = pd.read_csv(args.results)
    print(f"Loaded {len(df)} rows from {args.results}")

    for g_ratio in sorted(df["g_ratio"].unique()):
        df_g = df[df["g_ratio"] == g_ratio]
        plot_one_gratio(df_g, g_ratio, args.output_dir, args.dpi)


if __name__ == "__main__":
    main()
