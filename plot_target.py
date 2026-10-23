"""Plot target predictions from compatible saved tables, without refitting models.

Default: random split, Group 2, Vu, 100% training-pool availability.
Each parity point is the saved specimen-level mean of held-out predictions.
"""
import argparse
import hashlib
import json
from pathlib import Path
import string

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

from rc_sfrc.settings import TARGET_FAMILIES, TARGET_COLORS, TARGET_MARKERS
def save(fig, out, name):
    """Export the same figure in vector, print and preview formats."""
    import io
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for ext, dpi, suffix in [('pdf', None, ''), ('svg', None, ''), ('png', 600, ''), ('png', 180, '_preview')]:
        buffer = io.BytesIO()
        fig.savefig(buffer, format=ext, dpi=dpi, facecolor='white')
        path = out / (name + suffix + '.' + ext)
        path.write_bytes(buffer.getvalue())
    plt.close(fig)


ROOT = Path(__file__).resolve().parent


def setup():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
        "font.weight": "semibold", "axes.labelweight": "bold", "axes.titleweight": "bold",
        "axes.labelsize": 14, "axes.linewidth": 2.0, "axes.edgecolor": "#20262B",
        "text.color": "#20262B", "xtick.color": "#20262B", "ytick.color": "#20262B",
        "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
        "svg.fonttype": "none", "pdf.fonttype": 42})


def axes_style(ax):
    ax.tick_params(which="both", direction="in", top=True, right=True)
    ax.tick_params(which="major", length=5.5, width=1.4, pad=4)
    ax.tick_params(which="minor", length=3.2, width=1.1)


def select(data, mode, group, target, availability=None):
    mask = ((data.split_mode == mode) & (data.group == group)
            & (data.target == target) & data.family.isin(TARGET_FAMILIES))
    if availability is not None:
        mask &= np.isclose(data.availability, availability, rtol=0, atol=1e-9)
    return data.loc[mask].copy()


def parity(data, out, *, mode="random", group="Group2", target="Vu_kN", availability=1.0):
    q = select(data, mode, group, target, availability)
    if q.empty:
        raise ValueError("No saved predictions for this context.")
    if not np.isfinite(q[["actual", "predicted"]].to_numpy()).all():
        raise ValueError("Parity data contain nonfinite values.")
    fig, axs = plt.subplots(2, 3, figsize=(10.5, 7.0), sharex=True, sharey=True)
    rows, points, reference = [], [], None
    vals = q[["actual", "predicted"]].to_numpy()
    step = 200 if target == "Vu_kN" else 1
    high = max(step, np.ceil(vals.max() / step) * step)
    low = min(0, np.floor(vals.min() / step) * step)
    pad = .033 * (high - low)
    unit = "kN" if target == "Vu_kN" else "MPa"
    symbol = "V" if target == "Vu_kN" else r"\tau"
    for row, variant in enumerate(("HTL", "TO")):
        for col, family in enumerate(TARGET_FAMILIES):
            ax = axs[row, col]
            z = q[(q.variant == variant) & (q.family == family)].sort_values("Record_ID")
            if len(z) < 2 or z.Record_ID.duplicated().any():
                raise ValueError(f"Expected one saved average per specimen: {variant}-{family}.")
            identity = z[["Record_ID", "actual"]].reset_index(drop=True)
            if reference is None:
                reference = identity
            elif not identity.equals(reference):
                raise ValueError("Panels do not share the same specimens and observations.")
            y, pred = z.actual.to_numpy(), z.predicted.to_numpy()
            error = pred - y
            denominator = np.sum((y - y.mean()) ** 2)
            if denominator <= 0:
                raise ValueError("R2 is undefined for a constant response.")
            metrics = {"R2": float(1 - np.sum(error ** 2) / denominator),
                "RMSE": float(np.sqrt(np.mean(error ** 2))), "MAE": float(np.mean(abs(error)))}
            rows.append(dict(split_mode=mode, group=group, target=target, availability=availability,
                panel=string.ascii_lowercase[row * 3 + col], variant=variant, family=family, n=len(z), **metrics))
            points.append(z)
            color = TARGET_COLORS[family]
            ax.scatter(pred, y, s=19, marker=TARGET_MARKERS[family],
                facecolors=color if variant == "HTL" else "none", edgecolors=color,
                linewidths=.95, alpha=.88 if variant == "HTL" else 1, zorder=3)
            ax.plot([low - pad, high + pad], [low - pad, high + pad],
                color="#586473", ls="--", lw=1.6, zorder=1)
            ax.set(xlim=(low - pad, high + pad), ylim=(low - pad, high + pad), aspect="equal")
            ax.xaxis.set_major_locator(MultipleLocator(step))
            ax.yaxis.set_major_locator(MultipleLocator(step))
            ax.xaxis.set_minor_locator(MultipleLocator(step / 2))
            ax.yaxis.set_minor_locator(MultipleLocator(step / 2))
            axes_style(ax)
            ax.text(.03, .975, f"({string.ascii_lowercase[row * 3 + col]})", transform=ax.transAxes,
                va="top", fontweight="bold", fontsize=15)
            ax.text(.035, .87, f"$R^2$ = {metrics['R2']:.3f}\nRMSE = {metrics['RMSE']:.2f} {unit}\n"
                f"MAE = {metrics['MAE']:.2f} {unit}", transform=ax.transAxes, va="top",
                fontsize=11.2, fontweight="semibold", linespacing=1.3)
            ax.text(.97, .035, f"{variant}-{family}", transform=ax.transAxes,
                ha="right", va="bottom", fontweight="bold", fontsize=12.5)
            if col == 0:
                ax.set_ylabel(rf"${symbol}_{{u,\mathrm{{test}}}}$ ({unit})")
            if row == 1:
                ax.set_xlabel(rf"${symbol}_{{u,\mathrm{{pred}}}}$ ({unit})")
    fig.subplots_adjust(left=.09, right=.985, top=.982, bottom=.088, wspace=.09, hspace=.13)
    name = f"Parity_{mode}_{target}_{group}_availability{round(availability * 100):03d}_XGB_RF_GBT"
    save(fig, out, name)
    pd.DataFrame(rows).to_csv(out / (name + "_metrics.csv"), index=False)
    pd.concat(points, ignore_index=True).to_csv(out / (name + "_points.csv"), index=False)
    return name, rows


def learning(data, out, *, mode="random", group="Group2", target="Vu_kN"):
    q = select(data, mode, group, target)
    fig, axs = plt.subplots(3, 3, figsize=(10.5, 8.8), sharex=True, sharey="row")
    unit = "kN" if target == "Vu_kN" else "MPa"
    for row, metric in enumerate(("R2", "RMSE", "MAE")):
        for col, family in enumerate(TARGET_FAMILIES):
            ax = axs[row, col]
            for variant in ("TO", "HTL"):
                z = q[(q.family == family) & (q.variant == variant)].sort_values("availability")
                if len(z) != 10 or not np.allclose(z.availability, np.arange(1, 11) / 10):
                    raise ValueError(f"Expected 10 availability levels: {variant}-{family}.")
                x = z.availability.to_numpy() * 100
                y, sd = z[metric + "_mean"].to_numpy(), z[metric + "_std"].to_numpy()
                color = TARGET_COLORS[family] if variant == "HTL" else "#8C959C"
                ax.fill_between(x, y - sd, y + sd, color=color, alpha=.16 if variant == "HTL" else .07, lw=0)
                ax.plot(x, y, color=color, ls="-" if variant == "HTL" else "--", lw=2.4,
                    marker=TARGET_MARKERS[family], markersize=4.8,
                    markerfacecolor=color if variant == "HTL" else "white", markeredgewidth=1.2)
            axes_style(ax)
            ax.set(xlim=(7, 103), xticks=np.arange(10, 101, 10))
            ax.tick_params(labelsize=9)
            ax.text(.03, .96, f"({string.ascii_lowercase[row * 3 + col]})", transform=ax.transAxes,
                va="top", fontweight="bold", fontsize=11)
            if row == 0:
                ax.set_title(family, fontsize=13, fontweight="bold", pad=11)
            if col == 0:
                ax.set_ylabel(r"$R^2$" if metric == "R2" else f"{metric} ({unit})")
            if row == 2:
                ax.set_xlabel("Training-pool availability (%)", fontsize=10.5)
    handles = []
    for family in TARGET_FAMILIES:
        for variant in ("TO", "HTL"):
            color = TARGET_COLORS[family] if variant == "HTL" else "#8C959C"
            handles.append(Line2D([], [], color=color, ls="-" if variant == "HTL" else "--",
                marker=TARGET_MARKERS[family], mfc=color if variant == "HTL" else "white",
                ms=4.8, mew=1.2, lw=2.4, label=f"{variant}-{family}"))
    fig.subplots_adjust(left=.09, right=.985, top=.945, bottom=.135, hspace=.18, wspace=.15)
    fig.legend(handles=handles, ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(.54, .01),
        fontsize=10)
    name = f"Learning_{mode}_{target}_{group}_XGB_RF_GBT"
    save(fig, out, name)
    q["family"] = pd.Categorical(q.family, TARGET_FAMILIES, ordered=True)
    q.sort_values(["family", "variant", "availability"]).to_csv(out / (name + "_data.csv"), index=False)
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results/fixed_test_25")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/target_figures")
    parser.add_argument("--availability", type=float, default=1.0, help="Training-pool fraction; default 1.0 = 100%%")
    parser.add_argument("--split-mode", choices=["random", "study"], default="random")
    parser.add_argument("--group", choices=["Group1", "Group2"], default="Group2")
    parser.add_argument("--target", choices=["Vu_kN", "tau_u_MPa"], default="Vu_kN")
    parser.add_argument("--learning-curves", action="store_true", help="Also export the 10–100%% curves")
    args = parser.parse_args()
    if not 0 < args.availability <= 1:
        parser.error("--availability must be in (0, 1].")
    source = args.results / "tables/OOS_averaged_predictions_DIAGNOSTIC.csv.gz"
    if not source.is_file():
        parser.error("Evaluation tables are not included in this source release. Supply the original compatible tables with --results PATH.")
    setup()
    args.out.mkdir(parents=True, exist_ok=True)
    context = dict(mode=args.split_mode, group=args.group, target=args.target)
    name, rows = parity(pd.read_csv(source), args.out, availability=args.availability, **context)
    inputs = [source]
    plots = [name]
    if args.learning_curves:
        summary = args.results / "tables/metrics_mean_SD.csv"
        plots.append(learning(pd.read_csv(summary), args.out, **context))
        inputs.append(summary)
    provenance = {"target_order": TARGET_FAMILIES, "palette": TARGET_COLORS, "markers": TARGET_MARKERS,
        "context": context, "parity_availability": args.availability, "models_retrained": False,
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        "figures": plots, "parity_metrics": rows,
        "parity_scope": "Specimen-level averages of held-out predictions, diagnostic; not a single fitted model or mean split metric.",
        "learning_scope": "Mean and sample SD of separately computed test metrics across 25 repetitions.",
        "availability_definition": "Fraction of the training pool after reserving the test set; random split uses 159 training and 68 test specimens at 100%."}
    (args.out / "figure_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    (args.out / "CAPTIONS.txt").write_text(
        f"Parity: {args.group}, {args.split_mode} split, {args.availability:.0%} training-pool availability. "
        "Columns: XGB, RF, GBT; top: HTL (filled); bottom: TO (open). "
        "Each point is a specimen's saved mean held-out prediction across the repetitions in which it was tested. "
        "R2, RMSE and MAE are computed on these averaged predictions. These diagnostic metrics are distinct "
        "from the mean of the 25 split metrics and from an all-data deployment training fit. "
        "The dashed line is equality, not a fitted regression.\n\n"
        "Learning curves (if generated): means and ±1 sample SD over all 25 repetitions, "
        "using the unchanged exported summary table; bands are not confidence intervals. "
        "Availability is the fraction of the remaining training pool after the fixed test set is reserved. "
        "For random splitting, 100% means 159 training and 68 test specimens per repetition.\n")
    print(json.dumps({"output": str(args.out), "figures": plots, "parity_metrics": rows}, indent=2))


if __name__ == "__main__":
    main()
