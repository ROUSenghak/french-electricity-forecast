"""Auditable data shaping and figures for the regional comparison notebook."""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm
from matplotlib.ticker import MaxNLocator
from statsmodels.tsa.stattools import acf

from powercast.data.manifest import sha256_file, write_json_atomic
from powercast.visualization import BLUE, GOLD, INK, ORANGE, save_figure

LABELS = {
    "weekly_naive": "Weekly naive",
    "ridge_calendar_load": "Pooled Ridge",
    "ridge_calendar_load_weather": "Pooled Ridge + weather",
    "regional_ridge_calendar_load": "Regional Ridge",
    "arima_210": "ARIMA(2,1,0)",
    "sarima_100_100_24": "SARIMA(1,0,0)(1,0,0,24)",
}
ORDER_LABELS = {
    "arima_110": "ARIMA(1,1,0)",
    "arima_210": "ARIMA(2,1,0)",
    "arima_111": "ARIMA(1,1,1)",
    "sarima_100_100_24": "SARIMA(1,0,0)(1,0,0,24)",
    "sarima_200_100_24": "SARIMA(2,0,0)(1,0,0,24)",
}
REGIONS = {
    "11": "Île-de-France",
    "24": "Centre-Val de Loire",
    "27": "Bourgogne-Franche-Comté",
    "28": "Normandie",
    "32": "Hauts-de-France",
    "44": "Grand Est",
    "52": "Pays de la Loire",
    "53": "Bretagne",
    "75": "Nouvelle-Aquitaine",
    "76": "Occitanie",
    "84": "Auvergne-Rhône-Alpes",
    "93": "Provence-Alpes-Côte d’Azur",
}
BLUE_MAP = LinearSegmentedColormap.from_list("evidence_blue", ["#F1F5F9", BLUE])
SIGNED_MAP = LinearSegmentedColormap.from_list("evidence_signed", [BLUE, "#FAFAFA", ORANGE])
STYLES = ["-", "--", "-.", ":", (0, (5, 2)), (0, (3, 1, 1, 1))]
COLORS = ["#A7B0BA", "#8DB7D5", GOLD, BLUE, ORANGE, "#243447"]


def finish(fig, directory, name, title, subtitle):
    fig.suptitle(f"{title}\n{subtitle}", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save_figure(fig, f"{name}.png", directory=Path(directory), pdf=True)
    return fig


def read_predictions(results, fold, horizon, region=None):
    frame = pd.read_parquet(Path(results) / "predictions" / f"{fold}_h{horizon:02d}.parquet")
    if region is not None:
        frame = frame.loc[frame.region_code.eq(str(region))].copy()
    validate_predictions(frame)
    return frame.sort_values(["region_code", "target_ts_utc"])


def validate_predictions(frame):
    if frame.empty:
        raise ValueError("No predictions match the requested scope")
    if frame.duplicated(["region_code", "origin_ts_utc", "horizon_hours"]).any():
        raise ValueError("Duplicate forecast keys")
    if frame.target_ts_utc.max() >= pd.Timestamp("2024-01-01T00:00:00Z"):
        raise ValueError("Protected 2024 targets cannot enter visual evidence")
    if not (frame.origin_ts_utc + pd.to_timedelta(frame.horizon_hours, unit="h")).equals(
        frame.target_ts_utc
    ):
        raise ValueError("Forecast origins and horizons do not align")
    eligible = frame.loc[frame.common_eligible, ["target_load_mw", *LABELS]]
    if not np.isfinite(eligible.to_numpy()).all():
        raise ValueError("A common-eligible observation or forecast is missing")


def week_overlay(frame, start, directory):
    start = pd.Timestamp(start)
    end = start + pd.Timedelta(days=7)
    rows = frame.loc[frame.target_ts_utc.ge(start) & frame.target_ts_utc.lt(end)].copy()
    region = rows.region_code.iloc[0]
    horizon = int(rows.horizon_hours.iloc[0])
    if rows.region_code.nunique() != 1 or rows.horizon_hours.nunique() != 1:
        raise ValueError("Overlay must contain one region and one horizon")
    rows = rows.set_index("target_ts_utc").reindex(
        pd.date_range(start, end, inclusive="left", freq="h")
    )
    valid = rows.common_eligible.fillna(False).astype(bool)
    actual = rows.target_load_mw
    # Full grid and NaNs create visible breaks; never join across missing hours.
    predictions = rows[list(LABELS)].where(valid, np.nan)
    errors = predictions.sub(actual, axis=0)
    demand_values = np.r_[actual.to_numpy(), predictions.to_numpy().ravel()]
    low, high = np.nanmin(demand_values), np.nanmax(demand_values)
    pad = 0.06 * (high - low)
    error_limit = np.nanmax(np.abs(errors.to_numpy())) * 1.05
    fig, axes = plt.subplots(6, 2, figsize=(14, 14), sharex=True, sharey="col")
    for row, model in enumerate(LABELS):
        left, right = axes[row]
        left.plot(rows.index, actual, color=INK, label="Observed")
        left.plot(rows.index, predictions[model], color=BLUE, linestyle="--", label="Forecast")
        left.set(title=LABELS[model], ylabel="Demand (MW)", ylim=(low - pad, high + pad))
        right.axhline(0, color=INK, linewidth=1)
        right.plot(rows.index, errors[model], color=ORANGE)
        right.set(ylabel="Forecast − actual (MW)", ylim=(-error_limit, error_limit))
        if row == 0:
            left.legend(loc="upper right", ncols=2)
            right.set_title("Signed forecast error")
    for ax in axes[-1]:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b", tz=start.tz))
        ax.set_xlabel("Target time (UTC)")
    name = f"observed_forecast_{region}_{start:%Y%m%d}_h{horizon:02d}"
    return finish(
        fig,
        directory,
        name,
        "Observed demand and fixed-horizon forecasts",
        f"{REGIONS[region]} • {start:%d %b}–{end - pd.Timedelta(hours=1):%d %b %Y} • "
        f"horizon {horizon}h • "
        f"{int(valid.sum())}/168 common hours; calendar-selected window",
    )


def origin_trajectory(results, fold, region, origin, directory):
    origin = pd.Timestamp(origin)
    frames = [read_predictions(results, fold, h, region) for h in range(1, 25)]
    future = pd.concat([f.loc[f.origin_ts_utc.eq(origin)] for f in frames]).sort_values(
        "horizon_hours"
    )
    if len(future) != 24 or not future.common_eligible.all():
        raise ValueError("Choose an origin with all 24 common-eligible horizons")
    history = frames[0].loc[
        frames[0].target_ts_utc.between(
            origin - pd.Timedelta(hours=48), origin - pd.Timedelta(hours=1)
        )
    ]
    realized = frames[0].loc[
        frames[0].target_ts_utc.between(origin, origin + pd.Timedelta(hours=24))
    ]
    fig, axes = plt.subplots(3, 2, figsize=(13, 10), sharex=True, sharey=True)
    for ax, model in zip(axes.flat, LABELS, strict=True):
        ax.plot(history.target_ts_utc, history.target_load_mw, color=INK, label="Available history")
        ax.plot(
            realized.target_ts_utc,
            realized.target_load_mw,
            color=INK,
            linestyle=":",
            label="Observed after issue",
        )
        ax.plot(future.target_ts_utc, future[model], color=BLUE, label="Issued forecast")
        ax.axvline(origin, color=ORANGE, linestyle="--", linewidth=1)
        ax.set(title=LABELS[model], ylabel="Demand (MW)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M", tz=origin.tz))
    axes[0, 0].legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Target time (UTC); dashed vertical line = issue time")
    return finish(
        fig,
        directory,
        "single_origin",
        "One origin, 24 future forecasts",
        f"{REGIONS[region]} • issued {origin:%d %b %Y %H:%M UTC} • "
        "history available through origin − 1h",
    )


def closeness(frame, directory):
    rows = frame.loc[frame.common_eligible]
    if rows.region_code.nunique() != 1 or rows.horizon_hours.nunique() != 1:
        raise ValueError("Closeness panels require one region and one horizon")
    actual = rows.target_load_mw.to_numpy()
    limit = np.nanmax(rows[["target_load_mw", *LABELS]].to_numpy()) * 1.03
    fig, axes = plt.subplots(2, 3, figsize=(14, 10), sharex=True, sharey=True, layout="constrained")
    collections = []
    for ax, model in zip(axes.flat, LABELS, strict=True):
        collection = ax.hexbin(
            actual,
            rows[model],
            gridsize=45,
            extent=(0, limit, 0, limit),
            mincnt=1,
            cmap=BLUE_MAP,
            norm=LogNorm(vmin=1, vmax=len(rows)),
        )
        collections.append(collection)
        ax.plot([0, limit], [0, limit], color=INK, linestyle="--", linewidth=1)
        mae = np.abs(rows[model] - actual).mean()
        ax.set(
            title=f"{LABELS[model]}\nMAE {mae:,.0f} MW",
            xlabel="Observed (MW)",
            ylabel="Predicted (MW)",
            xlim=(0, limit),
            ylim=(0, limit),
            aspect="equal",
        )
        ax.set_title(f"{LABELS[model]}\nMAE {mae:,.0f} MW", fontsize=11)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(4))
    density_norm = LogNorm(vmin=1, vmax=max(float(c.get_array().max()) for c in collections))
    for collection in collections:
        collection.set_norm(density_norm)
    fig.colorbar(
        plt.cm.ScalarMappable(norm=density_norm, cmap=BLUE_MAP),
        ax=axes.ravel().tolist(),
        label="Observations per hexagon (log scale)",
        location="bottom",
        fraction=0.035,
        pad=0.06,
    )
    fig.suptitle(
        "Predicted versus observed demand\n"
        f"{REGIONS[rows.region_code.iloc[0]]} • {rows.fold.iloc[0]} • "
        f"horizon {int(rows.horizon_hours.iloc[0])}h • {len(rows):,} common hours",
        fontsize=13,
    )
    save_figure(fig, "predicted_vs_observed.png", directory=Path(directory), pdf=True)
    return fig


def horizon_comparison(results, directory):
    data = pd.read_csv(Path(results) / "metrics_by_horizon.csv")
    matrix = data.pivot(index="horizon_hours", columns="model", values="wape_percent")
    fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
    for model, color, style in zip(LABELS, COLORS, STYLES, strict=True):
        axes[0].plot(matrix.index, matrix[model], color=color, linestyle=style, label=LABELS[model])
        axes[1].plot(
            matrix.index,
            matrix[model] - matrix.regional_ridge_calendar_load,
            color=color,
            linestyle=style,
        )
    axes[0].set(ylabel="WAPE (%)", ylim=(0, None))
    axes[0].legend(ncols=2, fontsize=9)
    axes[1].axhline(0, color=INK, linewidth=1)
    axes[1].set(
        ylabel="WAPE − regional Ridge (pp)",
        xlabel="Forecast horizon (elapsed hours)",
        xlim=(1, 24),
        xticks=[1, 4, 8, 12, 16, 20, 24],
    )
    return finish(
        fig,
        directory,
        "horizon_comparison",
        "Forecast error and differences by horizon",
        "12 regions • 2021–2023 • same eligible rows • negative difference = improvement",
    )


def annotated_heatmap(ax, matrix, *, signed=False, fmt=".2f"):
    values = matrix.to_numpy(dtype=float)
    limit = max(float(np.nanmax(np.abs(values))), 1e-6)
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit) if signed else None
    image = ax.imshow(values, aspect="auto", cmap=SIGNED_MAP if signed else BLUE_MAP, norm=norm)
    ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(matrix.index)), matrix.index)
    ax.grid(False)
    for (row, column), value in np.ndenumerate(values):
        ax.text(
            column,
            row,
            format(value, fmt) if np.isfinite(value) else "FAILED",
            ha="center",
            va="center",
            fontsize=8,
            color="white"
            if np.isfinite(value)
            and (abs(value) > 0.65 * limit if signed else image.norm(value) > 0.65)
            else INK,
        )
    return image


def stability(results, directory):
    data = pd.read_csv(Path(results) / "metrics_by_region.csv", dtype={"region_code": str})
    matrix = data.pivot(index="region_code", columns="model", values="wape_percent")
    delta = matrix[list(LABELS)[1:]].sub(matrix.weekly_naive, axis=0)
    delta = delta.rename(index=REGIONS, columns=LABELS)
    fig, ax = plt.subplots(figsize=(12, 8))
    image = annotated_heatmap(ax, delta, signed=True)
    fig.colorbar(image, ax=ax, label="WAPE − weekly naive (percentage points)")
    finish(
        fig,
        directory,
        "regional_improvement",
        "Regional error relative to weekly naive",
        "2021–2023 • horizons 1–24 • blue/negative = improvement; orange/positive = worse",
    )
    years = pd.read_csv(Path(results) / "metrics_by_fold.csv")
    yearly_fig, ax = plt.subplots(figsize=(11, 5))
    for fold, marker, color in zip(
        sorted(years.fold.unique()), ["o", "s", "^"], [BLUE, GOLD, INK], strict=True
    ):
        values = years.loc[years.fold.eq(fold)].set_index("model").loc[list(LABELS)]
        ax.scatter(
            values.wape_percent,
            range(len(LABELS)),
            marker=marker,
            color=color,
            label=fold.removeprefix("validation_"),
            s=65,
        )
    ax.set(
        yticks=range(len(LABELS)),
        yticklabels=list(LABELS.values()),
        xlabel="WAPE (%)",
        xlim=(0, None),
    )
    ax.legend(title="Validation year", ncols=3)
    finish(
        yearly_fig,
        directory,
        "yearly_stability",
        "Error across validation years",
        "12 regions • horizons 1–24 • each dot is one year, not a confidence interval",
    )
    return fig, yearly_fig


def weekly_components(frame):
    """Pool error numerators on a common mask, retaining partial weeks explicitly."""
    validate_predictions(frame)
    eligible = frame.loc[frame.common_eligible].copy()
    day = eligible.target_ts_utc.dt.floor("D")
    eligible["week_start"] = day - pd.to_timedelta(day.dt.dayofweek, unit="D")
    eligible["horizon_band"] = np.where(eligible.horizon_hours.le(4), "1–4h", "5–24h")
    parts = []
    for model in LABELS:
        data = eligible[["fold", "week_start", "horizon_band"]].copy()
        data["model"] = model
        data["absolute_error_sum"] = np.abs(eligible[model] - eligible.target_load_mw)
        data["absolute_target_sum"] = np.abs(eligible.target_load_mw)
        data["observations"] = 1
        parts.append(
            data.groupby(["fold", "week_start", "horizon_band", "model"], as_index=False).sum(
                numeric_only=True
            )
        )
    return pd.concat(parts, ignore_index=True)


def build_weekly_evidence(results, directory):
    results, directory = Path(results), Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    parts, hashes = [], {}
    paths = sorted((results / "predictions").glob("*.parquet"))
    if len(paths) != 72:
        raise ValueError("Expected all 72 full-benchmark prediction partitions")
    for path in paths:
        frame = pd.read_parquet(path)
        parts.append(weekly_components(frame))
        hashes[str(path.resolve())] = sha256_file(path)
    groups = ["fold", "week_start", "horizon_band", "model"]
    table = pd.concat(parts).groupby(groups, as_index=False).sum(numeric_only=True)
    # Reconcile all weeks, including partial boundary weeks, before plotting only full weeks.
    totals = table.groupby("model")[
        ["absolute_error_sum", "absolute_target_sum", "observations"]
    ].sum()
    reference = pd.read_csv(results / "overall_metrics.csv").set_index("model")
    np.testing.assert_allclose(totals, reference.loc[totals.index, totals.columns], rtol=1e-10)
    starts = pd.to_datetime(table.fold.str.removeprefix("validation_") + "-01-01", utc=True)
    ends = starts + pd.offsets.YearBegin(1)
    table["full_calendar_week"] = table.week_start.ge(starts) & (
        table.week_start + pd.Timedelta(days=7)
    ).le(ends)
    table["wape_percent"] = 100 * table.absolute_error_sum / table.absolute_target_sum
    table.to_csv(directory / "weekly_metrics.csv", index=False)
    write_json_atomic(
        {
            "prediction_sha256": hashes,
            "partitions": len(paths),
            "aggregate_reconciliation": "passed",
            "week_timezone": "UTC",
            "partial_boundary_weeks": "saved, excluded from paired distribution",
        },
        directory / "visual_evidence_validation.json",
    )
    return table


def paired_differences(weekly, directory):
    data = weekly.loc[weekly.full_calendar_week]
    matrix = data.pivot(
        index=["fold", "week_start", "horizon_band"], columns="model", values="wape_percent"
    )
    counts = data.pivot(
        index=["fold", "week_start", "horizon_band"], columns="model", values="observations"
    )
    if matrix.isna().any().any() or not counts.nunique(axis=1).eq(1).all():
        raise ValueError("Paired comparisons require identical observations")
    pairs = [
        ("regional_ridge_calendar_load", "ridge_calendar_load", "Regional − pooled Ridge"),
        ("ridge_calendar_load_weather", "ridge_calendar_load", "Weather − load-only Ridge"),
        ("sarima_100_100_24", "regional_ridge_calendar_load", "SARIMA − regional Ridge"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    records = []
    for ax, (first, second, label) in zip(axes, pairs, strict=True):
        difference = matrix[first] - matrix[second]
        bands = [difference.xs(band, level="horizon_band") for band in ["1–4h", "5–24h"]]
        ax.boxplot(
            bands,
            tick_labels=["1–4h", "5–24h"],
            widths=0.5,
            medianprops={"color": BLUE},
            flierprops={"marker": ".", "alpha": 0.4},
        )
        ax.axhline(0, color=INK, linewidth=1)
        ax.set(title=label, xlabel="Forecast horizon band", ylabel="Weekly WAPE difference (pp)")
        for band, values in zip(["1–4h", "5–24h"], bands, strict=True):
            records.append(
                {
                    "comparison": label,
                    "horizon_band": band,
                    "weeks": len(values),
                    "median_difference_pp": values.median(),
                    "fraction_weeks_first_better": values.lt(0).mean(),
                }
            )
    pd.DataFrame(records).to_csv(Path(directory) / "paired_weekly_summary.csv", index=False)
    return finish(
        fig,
        directory,
        "paired_weekly_differences",
        "Paired weekly forecast errors",
        "12 regions • full UTC weeks in 2021–2023 • negative = first model better • "
        "distributions, not significance tests; panel scales differ",
    )


def bias_diagnostics(results, directory):
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), gridspec_kw={"height_ratios": [1, 1]})
    for ax, column in zip(axes, ["target_local_hour", "season"], strict=True):
        data = pd.read_csv(Path(results) / f"metrics_by_{column}.csv")
        matrix = data.pivot(index="model", columns=column, values="bias_mw").reindex(LABELS)
        if column == "season":
            matrix = matrix[["winter", "spring", "summer", "autumn"]]
        matrix = matrix.rename(index=LABELS)
        image = annotated_heatmap(ax, matrix, signed=True, fmt=".0f")
        fig.colorbar(image, ax=ax, label="Mean forecast − actual (MW)")
        ax.set_xlabel("Target hour in Europe/Paris" if column == "target_local_hour" else "Season")
    return finish(
        fig,
        directory,
        "bias_diagnostics",
        "Signed forecast error by hour and season",
        "12 regions • 2021–2023 • horizons 1–24 • blue = underprediction; "
        "orange = overprediction; separate colour scales",
    )


def parameter_figures(study, directory):
    study, directory = Path(study), Path(directory)
    overall = pd.read_csv(study / "overall_metrics.csv")
    folds = pd.read_csv(study / "metrics_by_fold.csv")
    horizons = pd.read_csv(study / "metrics_by_horizon.csv")
    ridge_names = [m for m in LABELS if "ridge" in m]
    figures = []
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, model in zip(axes, ridge_names, strict=True):
        rows = folds.loc[folds.model.eq(model)]
        for (fold, values), style, color in zip(
            rows.groupby("fold"), ["-", "--", ":"], [BLUE, GOLD, INK], strict=True
        ):
            values = values.sort_values("alpha")
            ax.plot(
                values.alpha,
                values.wape_percent,
                marker="o",
                linestyle=style,
                color=color,
                label=fold.removeprefix("validation_"),
            )
        ax.axvline(100, color=ORANGE, linestyle="--", linewidth=1)
        ax.set(
            xscale="log",
            xlabel="Ridge alpha (log scale)",
            ylabel="Validation WAPE (%)",
            title=LABELS[model],
        )
        ax.legend(title="Validation year")
    figures.append(
        finish(
            fig,
            directory,
            "ridge_alpha_curves",
            "Ridge regularization sensitivity",
            "12 regions • horizons 1, 4, 12, 24h • corrected fitting cutoff • "
            "vertical line = benchmark alpha 100",
        )
    )
    fig, axes = plt.subplots(1, 3, figsize=(14, 7))
    for ax, model in zip(axes, ridge_names, strict=True):
        matrix = horizons.loc[horizons.model.eq(model)].pivot(
            index="alpha", columns="horizon_hours", values="wape_percent"
        )
        delta = matrix.sub(matrix.min(axis=0), axis=1)
        delta.index = [f"{a:g}" for a in delta.index]
        image = annotated_heatmap(ax, delta, fmt=".3f")
        ax.set(title=LABELS[model], xlabel="Horizon (hours)", ylabel="Alpha")
        fig.colorbar(image, ax=ax, label="Excess WAPE above best tested alpha (pp)", shrink=0.7)
    figures.append(
        finish(
            fig,
            directory,
            "ridge_alpha_horizon",
            "Alpha sensitivity by forecast horizon",
            "12 regions • 2021–2023 • each column minimum = 0 • "
            "separate colour scales; minimum is within the tested grid",
        )
    )
    candidates = overall.loc[overall.cohort.eq("classical_3_regions")].copy()
    candidates["display_score"] = candidates.wape_percent.where(candidates.comparison_complete)
    matrix = horizons.loc[horizons.cohort.eq("classical_3_regions")].copy()
    matrix.loc[~matrix.comparison_complete, "wape_percent"] = np.nan
    matrix = matrix.pivot(index="model", columns="horizon_hours", values="wape_percent").rename(
        index=ORDER_LABELS
    )
    fig, ax = plt.subplots(figsize=(11, 5))
    image = annotated_heatmap(ax, matrix)
    fig.colorbar(image, ax=ax, label="Validation WAPE (%)")
    ax.set_xlabel("Horizon (hours)")
    figures.append(
        finish(
            fig,
            directory,
            "classical_order_comparison",
            "Classical specification comparison",
            "Regions 11, 24, 93 • 2021–2023 • five prespecified candidates • "
            "incomplete fits marked FAILED; no automatic model replacement",
        )
    )
    audit = pd.read_json(study / "fit_audit.json")
    runtimes = audit.loc[audit.cohort.eq("classical_3_regions")].groupby("model").fit_seconds.sum()
    fig, ax = plt.subplots(figsize=(11, 6))
    for model, row in candidates.set_index("model").iterrows():
        if row.comparison_complete:
            ax.scatter(runtimes[model], row.wape_percent, color=BLUE, s=65)
            ax.annotate(
                ORDER_LABELS[model],
                (runtimes[model], row.wape_percent),
                xytext=(6, -24) if model == "sarima_200_100_24" else (6, 12),
                textcoords="offset points",
                fontsize=8,
            )
    ax.margins(x=0.25, y=0.2)
    ax.set(
        xscale="log",
        xlabel="Summed fitting seconds across 9 fits (log scale)",
        ylabel="Validation WAPE (%)",
    )
    figures.append(
        finish(
            fig,
            directory,
            "classical_cost_accuracy",
            "Classical fitting cost and forecast error",
            "Regions 11, 24, 93 • 2021–2023 • horizons 1, 4, 12, 24h • "
            "machine-dependent fit time, not parallel wall time",
        )
    )
    ridge = overall.loc[overall.cohort.eq("ridge_12_regions") & overall.comparison_complete]
    best = ridge.loc[ridge.groupby("model").wape_percent.idxmin()]
    best[["model", "alpha", "wape_percent"]].to_csv(
        directory / "ridge_grid_minima.csv", index=False
    )
    return figures


def innovation_diagnostics(study, directory):
    series = {
        model: pd.read_parquet(Path(study) / f"innovations_{model}.parquet").innovation.to_numpy()
        for model in ["arima_210", "sarima_100_100_24"]
    }
    bins = np.histogram_bin_edges(
        np.concatenate([values[np.isfinite(values)] for values in series.values()]), bins=80
    )
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex="col", sharey="col")
    for row, (model, values) in enumerate(series.items()):
        correlations = acf(values, nlags=168, fft=True, missing="conservative")
        axes[row, 0].vlines(np.arange(1, 169), 0, correlations[1:], color=BLUE, linewidth=1)
        axes[row, 0].axhline(0, color=INK, linewidth=1)
        axes[row, 0].set(
            title=LABELS[model],
            xlabel="Lag in elapsed UTC hours",
            ylabel="Innovation autocorrelation",
            xticks=[1, 24, 48, 72, 120, 168],
        )
        axes[row, 1].hist(values[np.isfinite(values)], bins=bins, color=BLUE)
        axes[row, 1].axvline(0, color=INK, linestyle="--")
        axes[row, 1].set(xlabel="Standardized one-step innovation", ylabel="Observed hours")
    return finish(
        fig,
        directory,
        "innovation_diagnostics",
        "Training innovation diagnostics",
        "Île-de-France • 2017–2022 fitting window • first 168 hours omitted • "
        "missing grid hours retained; these are not overlapping multi-step errors",
    )
