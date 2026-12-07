"""
Statistical analysis and visualisation for the D-P Gap study.

Computes:
  • Declarative Accuracy  (DA)
  • Procedural Accuracy   (PA)
  • Primed Accuracy       (PrA)
  • D-P Gap  = DA − PA
  • Priming Effect = PrA − PA
  • Per-rule and per-complexity breakdowns
  • Statistical tests (paired t-tests, Wilcoxon, ANOVA, correlations)
  • Publication-quality figures (Scissors Graph, Heatmap, Complexity Scatter)

Usage:
    python -m src.analysis --input results/experiment_results.csv
"""

from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Mapping

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)

# Colour palette
C_DEC = "#2563eb"   # blue  — declarative
C_PRO = "#dc2626"   # red   — procedural
C_PRI = "#16a34a"   # green — primed


def _init_plot_theme() -> None:
    import seaborn as sns
    sns.set_theme(style="whitegrid", font_scale=1.1)


def _save_fig(fig: Any, output_dir: Path, stem: str) -> None:
    import matplotlib.pyplot as plt
    fig.tight_layout()
    fig.savefig(output_dir / f"{stem}.pdf", dpi=300)
    fig.savefig(output_dir / f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"  → Saved {stem}.pdf/png")


def load_results(path: Path) -> pd.DataFrame:
    import pandas as pd
    return pd.read_csv(path)


# ── Aggregate metrics (single-pass O(N)) ─────────────────────────────────────

def compute_rule_metrics(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Compute per-rule aggregated metrics in a single O(N) pass over row dicts."""
    # Per-rule accumulator: [rule_name, complexity, da_sum, da_n, pa_sum, pa_n, pra_sum, pra_n]
    acc: dict[str, list[Any]] = {}
    acc_get = acc.get
    for row in rows:
        rid = row["rule_id"]
        slot = acc_get(rid)
        if slot is None:
            slot = [row["rule_name"], row["complexity"], 0.0, 0, 0.0, 0, 0.0, 0]
            acc[rid] = slot
        cond = row["condition"]
        score = row["score"]
        if type(score) is not float:
            score = float(score)
        if cond == "declarative":
            slot[2] += score
            slot[3] += 1
        elif cond == "procedural":
            slot[4] += score
            slot[5] += 1
        elif cond == "primed":
            slot[6] += score
            slot[7] += 1

    out: list[dict[str, Any]] = []
    for rid in sorted(acc):
        name, comp, da_s, da_n, pa_s, pa_n, pra_s, pra_n = acc[rid]
        da = da_s / da_n if da_n else math.nan
        pa = pa_s / pa_n if pa_n else math.nan
        pra = pra_s / pra_n if pra_n else math.nan
        out.append({
            "rule_id": rid,
            "rule_name": name,
            "complexity": comp,
            "DA": da,
            "PA": pa,
            "PrA": pra,
            "DP_Gap": da - pa,
            "Priming_Effect": pra - pa,
        })
    return out


def summarize_outcome_partition(scores: Iterable[float]) -> dict[str, int | float]:
    """Partition discrete rubric scores into correct (=1), partial (0<s<1), incorrect (=0)."""
    n_correct = n_partial = n_incorrect = 0
    total_score = 0.0
    for s in scores:
        val = float(s)
        if not (0.0 <= val <= 1.0):
            raise ValueError(f"score must be finite and in [0.0, 1.0], got {val!r}")
        total_score += val
        if val >= 1.0:
            n_correct += 1
        elif val <= 0.0:
            n_incorrect += 1
        else:
            n_partial += 1
    n_total = n_correct + n_partial + n_incorrect
    return {
        "n_correct": n_correct,
        "n_partial": n_partial,
        "n_incorrect": n_incorrect,
        "n_total": n_total,
        "mean_score": total_score / n_total if n_total else math.nan,
    }


def compute_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-rule aggregated metrics from a results DataFrame."""
    import pandas as pd
    rows = (
        {"rule_id": rid, "rule_name": rn, "complexity": c, "condition": cond, "score": sc}
        for rid, rn, c, cond, sc in zip(
            df["rule_id"], df["rule_name"], df["complexity"], df["condition"], df["score"]
        )
    )
    return pd.DataFrame(compute_rule_metrics(rows))


def print_summary(metrics: pd.DataFrame) -> None:
    """Print a formatted summary table."""
    print("\n" + "=" * 80)
    print("  D-P GAP EXPERIMENT — RESULTS SUMMARY")
    print("=" * 80)
    print(f"\n{'Rule':<30} {'DA':>6} {'PA':>6} {'PrA':>6} {'Gap':>7} {'Prime':>7}")
    print("-" * 70)
    for _, r in metrics.iterrows():
        print(
            f"  {r['rule_name']:<28} {r['DA']:>5.2f} {r['PA']:>5.2f} "
            f"{r['PrA']:>5.2f} {r['DP_Gap']:>+6.2f} {r['Priming_Effect']:>+6.2f}"
        )
    print("-" * 70)
    print(
        f"  {'OVERALL MEAN':<28} {metrics['DA'].mean():>5.2f} {metrics['PA'].mean():>5.2f} "
        f"{metrics['PrA'].mean():>5.2f} {metrics['DP_Gap'].mean():>+6.2f} "
        f"{metrics['Priming_Effect'].mean():>+6.2f}"
    )
    print("=" * 80)


# ── Statistical tests ────────────────────────────────────────────────────────

def _print_stats(results: dict[str, Any], title: str = "STATISTICAL TESTS") -> None:
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)
    for key, val in results.items():
        if isinstance(val, dict):
            parts = "  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in val.items())
            print(f"  {key}: {parts}")
        else:
            print(f"  {key}: {val:.4f}")
    print("=" * 60)


def run_statistics(df: pd.DataFrame, metrics: pd.DataFrame) -> dict[str, Any]:
    """Run core statistical tests."""
    from scipy import stats

    results: dict[str, Any] = {}
    da_scores = metrics["DA"].values
    pa_scores = metrics["PA"].values
    pra_scores = metrics["PrA"].values

    t_da_pa, p_da_pa = stats.ttest_rel(da_scores, pa_scores)
    results["DA_vs_PA_ttest"] = {"t": t_da_pa, "p": p_da_pa}

    t_pra_pa, p_pra_pa = stats.ttest_rel(pra_scores, pa_scores)
    results["PrA_vs_PA_ttest"] = {"t": t_pra_pa, "p": p_pra_pa}

    if len(da_scores) >= 6:
        try:
            w_stat, p_wilcox = stats.wilcoxon(da_scores, pa_scores)
            results["DA_vs_PA_wilcoxon"] = {"W": w_stat, "p": p_wilcox}
        except ValueError:
            results["DA_vs_PA_wilcoxon"] = {"note": "Insufficient variance"}

    rho, p_rho = stats.spearmanr(metrics["complexity"], metrics["DP_Gap"])
    results["complexity_vs_gap_spearman"] = {"rho": rho, "p": p_rho}

    diff = da_scores - pa_scores
    results["DA_PA_cohens_d"] = diff.mean() / diff.std() if diff.std() > 0 else 0

    f_stat, p_anova = stats.f_oneway(
        df.loc[df["condition"] == "declarative", "score"],
        df.loc[df["condition"] == "procedural", "score"],
        df.loc[df["condition"] == "primed", "score"],
    )
    results["one_way_ANOVA"] = {"F": f_stat, "p": p_anova}

    _print_stats(results)
    return results


# ── Figures ──────────────────────────────────────────────────────────────────

def plot_scissors(metrics: pd.DataFrame, output_dir: Path) -> None:
    """The Scissors Graph — rules sorted by complexity vs DA, PA, PrA."""
    import matplotlib.pyplot as plt
    _init_plot_theme()

    m = metrics.sort_values("complexity")
    fig, ax = plt.subplots(figsize=(12, 6))
    x = range(len(m))
    ax.plot(x, m["DA"], "o-", color=C_DEC, label="Declarative (DA)", linewidth=2)
    ax.plot(x, m["PA"], "s--", color=C_PRO, label="Procedural (PA)", linewidth=2)
    ax.plot(x, m["PrA"], "^:", color=C_PRI, label="Primed (PrA)", linewidth=2)
    ax.fill_between(x, m["DA"], m["PA"], alpha=0.12, color="#f59e0b", label="D-P Gap")

    ax.set_xticks(list(x))
    ax.set_xticklabels(
        [f"{r['rule_name']}\n(C={r['complexity']})" for _, r in m.iterrows()],
        rotation=45, ha="right", fontsize=8,
    )
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_xlabel("Logical Rule (sorted by complexity)", fontsize=12)
    ax.set_title("The Scissors Graph: Declarative vs. Procedural Accuracy", fontsize=14)
    ax.set_ylim(-0.05, 1.1)
    ax.legend(loc="upper right")
    _save_fig(fig, output_dir, "scissors_graph")


def plot_heatmap(metrics: pd.DataFrame, output_dir: Path) -> None:
    """Heatmap: rules × conditions."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    _init_plot_theme()

    m = metrics.sort_values("complexity")
    fig, ax = plt.subplots(figsize=(6, 10))
    sns.heatmap(
        m[["DA", "PA", "PrA"]].values,
        annot=True, fmt=".2f",
        xticklabels=["Declarative", "Procedural", "Primed"],
        yticklabels=list(m["rule_name"]),
        cmap="RdYlGn", vmin=0, vmax=1, ax=ax,
    )
    ax.set_title("Accuracy Heatmap by Rule × Condition", fontsize=14)
    _save_fig(fig, output_dir, "heatmap")


def plot_complexity_scatter(metrics: pd.DataFrame, output_dir: Path) -> None:
    """Scatter: complexity vs D-P Gap with regression line."""
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy import stats
    _init_plot_theme()

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(metrics["complexity"], metrics["DP_Gap"], s=80, c=C_PRO, alpha=0.7, edgecolors="k")

    slope, intercept, r_val, p_val, _ = stats.linregress(metrics["complexity"], metrics["DP_Gap"])
    xs = np.linspace(metrics["complexity"].min() - 0.5, metrics["complexity"].max() + 0.5, 100)
    ax.plot(xs, intercept + slope * xs, "--", color=C_DEC, linewidth=2, label=f"r = {r_val:.2f}, p = {p_val:.3f}")

    for _, r in metrics.iterrows():
        ax.annotate(r["rule_name"], (r["complexity"], r["DP_Gap"]), fontsize=7, ha="left", va="bottom")

    ax.set_xlabel("Rule Complexity", fontsize=12)
    ax.set_ylabel("D-P Gap (DA − PA)", fontsize=12)
    ax.set_title("Does Complexity Predict the D-P Gap?", fontsize=14)
    ax.axhline(0, color="gray", linestyle=":", alpha=0.5)
    ax.legend()
    _save_fig(fig, output_dir, "complexity_scatter")


def plot_priming_bars(metrics: pd.DataFrame, output_dir: Path) -> None:
    """Grouped bar chart: PA vs PrA per rule (priming effect)."""
    import matplotlib.pyplot as plt
    import numpy as np
    _init_plot_theme()

    m = metrics.sort_values("complexity")
    x = np.arange(len(m))
    w = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - w / 2, m["PA"], w, label="Procedural (PA)", color=C_PRO, alpha=0.8)
    ax.bar(x + w / 2, m["PrA"], w, label="Primed (PrA)", color=C_PRI, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(list(m["rule_name"]), rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Accuracy")
    ax.set_title("Priming Effect: Does a Rule Reminder Help?", fontsize=14)
    ax.legend()
    ax.set_ylim(0, 1.15)
    _save_fig(fig, output_dir, "priming_bars")


def plot_overall_summary(metrics: pd.DataFrame, output_dir: Path) -> None:
    """Overall bar chart: mean DA, PA, PrA with error bars."""
    import matplotlib.pyplot as plt
    _init_plot_theme()

    means = [metrics["DA"].mean(), metrics["PA"].mean(), metrics["PrA"].mean()]
    sems = [metrics["DA"].sem(), metrics["PA"].sem(), metrics["PrA"].sem()]
    labels = ["Declarative\n(DA)", "Procedural\n(PA)", "Primed\n(PrA)"]

    fig, ax = plt.subplots(figsize=(6, 5))
    bars = ax.bar(labels, means, yerr=sems, capsize=5, color=[C_DEC, C_PRO, C_PRI], alpha=0.85, edgecolor="k")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Mean Accuracy (± SEM)")
    ax.set_title("Overall Performance by Condition", fontsize=14)
    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.03, f"{m:.2f}", ha="center", fontsize=11, fontweight="bold")
    _save_fig(fig, output_dir, "overall_summary")


def plot_all_figures(metrics: pd.DataFrame, output_dir: Path) -> None:
    """Generate the standard 5-figure suite for a metrics table."""
    plot_scissors(metrics, output_dir)
    plot_heatmap(metrics, output_dir)
    plot_complexity_scatter(metrics, output_dir)
    plot_priming_bars(metrics, output_dir)
    plot_overall_summary(metrics, output_dir)


# ── Main pipeline ────────────────────────────────────────────────────────────

def run_analysis(input_path: Path, output_dir: Path | None = None) -> None:
    """Run the full analysis pipeline."""
    output_dir = output_dir or input_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_results(input_path)
    print(f"Loaded {len(df)} data points from {input_path}")

    metrics = compute_metrics(df)
    print_summary(metrics)
    metrics.to_csv(output_dir / "metrics_summary.csv", index=False)

    run_statistics(df, metrics)

    print("\nGenerating figures...")
    plot_all_figures(metrics, output_dir)
    print("\n✓ Analysis complete!")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Analyse D-P Gap results")
    parser.add_argument("--input", required=True, help="Path to experiment_results.csv")
    parser.add_argument("--output-dir", default=None, help="Output directory for figures")
    args = parser.parse_args()
    run_analysis(Path(args.input), Path(args.output_dir) if args.output_dir else None)
