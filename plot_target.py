"""Plot target predictions from compatible saved tables, without refitting models.

Default: random split, Group 2, Vu, largest saved training-pool fraction.
Parity panels and --learning-curves use one held-out mean prediction per beam.
Use --split-learning-curves for the separate mean and SD of test-set metrics.
"""
import argparse
import hashlib
import json
from pathlib import Path
import string
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, MultipleLocator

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


def levels(table, mode, group, target):
    values = np.sort(select(table, mode, group, target).availability.unique().astype(float))
    if not len(values):
        raise ValueError(f"No saved holdouts for {mode}, {group}, {target}. Check the split mode and run.")
    if not np.all(np.isfinite(values) & (values > 0) & (values <= 1)):
        raise ValueError("Saved availability must be a training-pool fraction in (0, 1].")
    return values


def coverage_text(panel):
    n = panel.Record_ID.nunique()
    if "n_total" not in panel:
        return f"Each panel covers {n} specimens with held-out predictions."
    total = panel.n_total.unique()
    if len(total) != 1 or not np.isfinite(total[0]) or int(total[0]) != total[0] or total[0] < n:
        raise ValueError("Invalid specimen count in the saved averages.")
    count = int(total[0])
    text = f"Each panel covers {n} of {count} specimens."
    if n < count:
        text += f" The remaining {count - n} had no held-out predictions and are omitted."
    return text


def select_parity(data, mode, group, target, availability=None):
    available = levels(data, mode, group, target)
    if availability is None:
        availability = float(available[-1])
    q = select(data, mode, group, target, availability)
    if q.empty:
        choices = ", ".join(f"{x:g}" for x in available)
        raise ValueError(f"No predictions at this fraction. Choose --availability from {choices}.")
    if q.availability.nunique() != 1:
        raise ValueError("More than one saved fraction matches --availability.")
    return q, float(q.availability.iloc[0])


def specimen_panels(data):
    """Check matched beams across models and fractions, then score each beam once."""
    reference = None
    if data.Record_ID.isna().any() or data.Record_ID.astype(str).str.strip().eq("").any():
        raise ValueError("Missing Record_ID in averaged predictions.")
    if not np.isfinite(data[["actual", "predicted"]].to_numpy(dtype=float)).all():
        raise ValueError("Saved specimen averages contain nonfinite values.")
    if not data.variant.isin(["HTL", "TO"]).all():
        raise ValueError("Expected HTL and TO in the saved specimen averages.")
    if "n_heldout_predictions" in data:
        counts = data.n_heldout_predictions.to_numpy(dtype=float)
        if not np.all(np.isfinite(counts) & (counts >= 1) & (counts % 1 == 0)):
            raise ValueError("Invalid number of held-out predictions.")
    coverage_text(data)
    identity_columns = ["Record_ID", "actual"]
    if "n_heldout_predictions" in data:
        identity_columns.append("n_heldout_predictions")
    for share, subset in data.groupby("availability", sort=True):
        for variant in ("HTL", "TO"):
            for family in TARGET_FAMILIES:
                z = subset[(subset.variant == variant) & (subset.family == family)].sort_values("Record_ID")
                if len(z) < 2 or z.Record_ID.duplicated().any():
                    raise ValueError(f"Expected one saved average per specimen for {variant}-{family} at {share:g}.")
                identity = z[identity_columns].reset_index(drop=True)
                if reference is None:
                    reference = identity
                elif not identity.equals(reference):
                    raise ValueError("Models and fractions must share specimens, observations and holdout counts.")
                y, pred = z.actual.to_numpy(float), z.predicted.to_numpy(float)
                error = pred - y
                denominator = np.sum((y - y.mean()) ** 2)
                if denominator <= 0:
                    raise ValueError("R2 is undefined for a constant response.")
                metrics = {"R2": float(1 - np.sum(error ** 2) / denominator),
                           "RMSE": float(np.sqrt(np.mean(error ** 2))), "MAE": float(np.mean(abs(error)))}
                yield share, variant, family, z, metrics


def specimen_curves(data, mode, group, target):
    """Recreate the Fig. 7 statistic at each saved training fraction."""
    if len(levels(data, mode, group, target)) < 2:
        raise ValueError("Learning curves need at least two saved training fractions.")
    q = select(data, mode, group, target)
    rows = []
    for share, variant, family, z, metrics in specimen_panels(q):
        row = dict(split_mode=mode, group=group, target=target, availability=share,
                   variant=variant, family=family, n=len(z), **metrics)
        if "n_total" in z:
            row["n_total"] = int(z.n_total.iloc[0])
        if "n_heldout_predictions" in z:
            row["min_holdouts"] = int(z.n_heldout_predictions.min())
            row["max_holdouts"] = int(z.n_heldout_predictions.max())
        rows.append(row)
    return pd.DataFrame(rows)


def parity(data, out, *, mode="random", group="Group2", target="Vu_kN", availability=None):
    out = Path(out)
    q, availability = select_parity(data, mode, group, target, availability)
    panels = list(specimen_panels(q))
    fig, axs = plt.subplots(2, 3, figsize=(10.5, 7.0), sharex=True, sharey=True)
    rows, points = [], []
    vals = q[["actual", "predicted"]].to_numpy()
    ticks = MaxNLocator(nbins=5).tick_values(min(0, vals.min()), vals.max())
    step = ticks[1] - ticks[0]
    high = max(step, np.ceil(vals.max() / step) * step)
    low = min(0, np.floor(vals.min() / step) * step)
    pad = .033 * (high - low)
    unit = "kN" if target == "Vu_kN" else "MPa"
    symbol = "V" if target == "Vu_kN" else r"\tau"
    for index, (_, variant, family, z, metrics) in enumerate(panels):
        row, col = divmod(index, len(TARGET_FAMILIES))
        ax = axs[row, col]
        y, pred = z.actual.to_numpy(), z.predicted.to_numpy()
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
    percent = f"{availability * 100:g}".zfill(3).replace(".", "p")
    name = f"Parity_{mode}_{target}_{group}_availability{percent}_XGB_RF_GBT"
    save(fig, out, name)
    pd.DataFrame(rows).to_csv(out / (name + "_metrics.csv"), index=False)
    pd.concat(points, ignore_index=True).to_csv(out / (name + "_points.csv"), index=False)
    return name, rows


def learning_levels(data, mode, group, target):
    shares = levels(data, mode, group, target)
    if len(shares) < 2:
        raise ValueError("Learning curves need at least two saved training fractions. "
                         "Omit both curve options to plot only the parity panels.")
    q = select(data, mode, group, target)
    for family in TARGET_FAMILIES:
        for variant in ("TO", "HTL"):
            z = q[(q.family == family) & (q.variant == variant)]
            if not np.array_equal(np.sort(z.availability.to_numpy()), shares):
                raise ValueError(f"Missing or duplicate training fractions for {variant}-{family}.")
            for metric in ("R2", "RMSE", "MAE"):
                mean, sd = z[metric + "_mean"], z[metric + "_std"]
                if not np.isfinite(mean).all() or np.isinf(sd).any() or (sd < 0).any():
                    raise ValueError(f"Invalid {metric} summary for {variant}-{family}.")
                counts = z.get(metric + "_count")
                if counts is not None and (not np.isfinite(counts).all() or (counts < 1).any()
                                           or (counts % 1 != 0).any() or (sd.isna() & (counts > 1)).any()):
                    raise ValueError(f"Inconsistent {metric} count or SD for {variant}-{family}.")
    return shares


def learning(data, out, *, mode="random", group="Group2", target="Vu_kN", split_summary=False):
    """Draw specimen scores or split summaries with separate labels and filenames."""
    out = Path(out)
    shares = levels(data, mode, group, target)
    q = select(data, mode, group, target)
    fig, axs = plt.subplots(3, 3, figsize=(10.5, 8.8), sharex=True, sharey="row")
    unit = "kN" if target == "Vu_kN" else "MPa"
    for row, metric in enumerate(("R2", "RMSE", "MAE")):
        for col, family in enumerate(TARGET_FAMILIES):
            ax = axs[row, col]
            for variant in ("TO", "HTL"):
                z = q[(q.family == family) & (q.variant == variant)].sort_values("availability")
                x = z.availability.to_numpy() * 100
                if split_summary:
                    y, sd = z[metric + "_mean"].to_numpy(), z[metric + "_std"].to_numpy()
                    color = TARGET_COLORS[family] if variant == "HTL" else "#8C959C"
                    marker = TARGET_MARKERS[family]
                    if np.isfinite(sd).any():
                        ax.fill_between(x, y - sd, y + sd, color=color,
                                        alpha=.16 if variant == "HTL" else .07, lw=0)
                else:
                    y = z[metric].to_numpy()
                    color = "black"
                    marker = "s" if variant == "HTL" else "o"
                ax.plot(x, y, color=color, ls="-" if variant == "HTL" else "--", lw=2.4,
                    marker=marker, markersize=4.8, label=variant,
                    markerfacecolor=color if variant == "HTL" else "white", markeredgewidth=1.2)
            axes_style(ax)
            pad = (x[-1] - x[0]) * .04
            ax.set_xlim(x[0] - pad, x[-1] + pad)
            if not split_summary and len(shares) == 10 and np.allclose(x, np.arange(10, 101, 10)):
                ax.set_xticks(np.arange(20, 101, 20))
            elif len(shares) <= 10 and np.diff(x).min() >= .10 * (x[-1] - x[0]):
                ax.set_xticks(x)
            else:
                ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
            ax.tick_params(labelsize=9)
            panel = f"({string.ascii_lowercase[row * 3 + col]})"
            ax.set_title(panel + (f" {family}" if row == 0 else ""), loc="left",
                         fontsize=13, fontweight="bold", pad=6)
            if col == 0:
                ax.set_ylabel(r"$R^2$" if metric == "R2" else f"{metric} ({unit})")
            if row == 2:
                ax.set_xlabel("Training availability (%)", fontsize=10.5)
    if split_summary:
        handles = []
        for family in TARGET_FAMILIES:
            for variant in ("TO", "HTL"):
                color = TARGET_COLORS[family] if variant == "HTL" else "#8C959C"
                handles.append(Line2D([], [], color=color, ls="-" if variant == "HTL" else "--",
                    marker=TARGET_MARKERS[family], mfc=color if variant == "HTL" else "white",
                    ms=4.8, mew=1.2, lw=2.4, label=f"{variant}-{family}"))
        kind = "split_mean_SD"
    else:
        handles = axs[0, 0].lines
        kind = "specimen_averages"
    fig.subplots_adjust(left=.09, right=.985, top=.945, bottom=.14, hspace=.28, wspace=.15)
    fig.legend(handles=handles, ncol=3 if split_summary else 2, frameon=False,
               loc="lower center", bbox_to_anchor=(.54, .01), fontsize=10)
    name = f"Learning_{kind}_{mode}_{target}_{group}_XGB_RF_GBT"
    save(fig, out, name)
    q["family"] = pd.Categorical(q.family, TARGET_FAMILIES, ordered=True)
    q.sort_values(["family", "variant", "availability"]).to_csv(out / (name + "_data.csv"), index=False)
    return name


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "runs/my_models",
                        help="Run directory containing tables/ (default runs/my_models)")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/target_figures")
    parser.add_argument("--availability", type=float, help="Training fraction, default largest available")
    parser.add_argument("--split-mode", choices=["random", "study"], default="random")
    parser.add_argument("--group", choices=["Group1", "Group2"], default="Group2")
    parser.add_argument("--target", choices=["Vu_kN", "tau_u_MPa"], default="Vu_kN")
    parser.add_argument("--learning-curves", action="store_true",
                        help="Score each beam's mean held-out prediction at each fraction (Fig. 7)")
    parser.add_argument("--split-learning-curves", action="store_true",
                        help="Also plot the mean and SD of the split-level test metrics")
    args = parser.parse_args(argv)
    if args.availability is not None and not 0 < args.availability <= 1:
        parser.error("--availability must be in (0, 1].")
    source = args.results / "tables/OOS_averaged_predictions_DIAGNOSTIC.csv.gz"
    if not source.is_file():
        parser.error(f"Missing {source}. Use --results to select a run with saved holdout evaluation.")
    setup()
    context = dict(mode=args.split_mode, group=args.group, target=args.target)
    inputs = [source]
    learning_note = ""
    split_note = ""
    try:
        # A numeric-looking ID or even the literal ID "NA" must survive round-tripping.
        frame = pd.read_csv(source, dtype={"Record_ID": str}, keep_default_na=False)
        selected, fraction = select_parity(frame, **context, availability=args.availability)
        coverage = coverage_text(selected)
        if args.learning_curves:
            curves = specimen_curves(frame, **context)
            learning_note = (
                f"Learning curves for {args.group}, {args.split_mode} splits. "
                "At each training fraction, each beam contributes its mean held-out prediction once. "
                f"R², RMSE and MAE are computed across {int(curves.n.iloc[0])} beams. "
                "Solid squares show HTL and open circles show TO."
            )
        if args.split_learning_curves:
            summary = args.results / "tables/metrics_mean_SD.csv"
            split_curves = pd.read_csv(summary)
            learning_levels(split_curves, **context)
            inputs.append(summary)
            q = select(split_curves, **context)
            count = q["R2_count"].unique() if "R2_count" in q else []
            repeats = f" ({int(count[0])} per setting)" if len(count) == 1 else ""
            split_note = (
                f"Split summaries for {args.group}, {args.split_mode} splits. "
                f"Curves show the mean of the split-level test metrics{repeats}. "
                "Shading spans one sample standard deviation on either side of the mean "
                "where repeated measurements are available."
            )
        if "n_total" in selected and selected.Record_ID.nunique() < selected.n_total.iloc[0]:
            print(coverage, file=sys.stderr)
        name, rows = parity(selected, args.out, availability=fraction, **context)
        plots = [name]
        if args.learning_curves:
            plots.append(learning(curves, args.out, **context))
        if args.split_learning_curves:
            plots.append(learning(split_curves, args.out, split_summary=True, **context))
    except (ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
        plt.close("all")
        parser.error(f"Cannot plot these evaluation tables. {exc}")

    scope = ("Each point is the specimen's mean prediction over its held-out appearances. "
             "The plotted R², RMSE and MAE describe these averages. The dashed line shows equality.")
    definition = "Availability is the fraction of the training pool used after reserving the test set."
    provenance = {"target_order": TARGET_FAMILIES, "palette": TARGET_COLORS, "markers": TARGET_MARKERS,
        "context": context, "parity_availability": fraction, "models_retrained": False,
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        "figures": plots, "parity_metrics": rows, "coverage": coverage,
        "parity_scope": scope, "learning_scope": learning_note or None,
        "split_learning_scope": split_note or None,
        "availability_definition": definition}
    (args.out / "figure_provenance.json").write_text(
        json.dumps(provenance, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    caption = (f"{args.group}, {args.split_mode} split, {fraction * 100:g}% training availability. "
               "Columns show XGB, RF and GBT. The upper row uses filled HTL markers and the lower "
               f"row uses open TO markers. {coverage} {scope} {definition}")
    if learning_note:
        caption += "\n\n" + learning_note
    if split_note:
        caption += "\n\n" + split_note
    (args.out / "CAPTIONS.txt").write_text(caption + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.out), "figures": plots, "parity_metrics": rows}, indent=2))


if __name__ == "__main__":
    main()
