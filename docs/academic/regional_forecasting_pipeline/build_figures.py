"""Read-only development evidence export for the accompanying LaTeX methods report.

No model fitting, protected-target access, or writes to scientific artifacts occur here.
Run from any directory with the project's native training Python environment.
"""

import hashlib
import json
import sqlite3
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
REPO = BASE.parents[2]
ART = REPO / "artifacts/regional_release_v2"
FIG = BASE / "figures"
DATA = BASE / "evidence"
BLUE, ORANGE, GREEN, GRAY = "#0072B2", "#D55E00", "#009E73", "#687782"
LABELS = {
    "weekly_naive": "Weekly naive",
    "pooled_ridge": "Pooled Ridge",
    "regional_ridge": "Regional Ridge",
    "arima_110": "ARIMA (1,1,0)",
    "arima_210": "ARIMA (2,1,0)",
    "arima_111": "ARIMA (1,1,1)",
    "sarima_100": "SARIMA (1,0,0) x (1,0,0,24)",
    "sarima_200": "SARIMA (2,0,0) x (1,0,0,24)",
}
REGIONS = {
    "11": "Ile-de-France",
    "24": "Centre-Val de Loire",
    "27": "Bourgogne-Franche-Comte",
    "28": "Normandie",
    "32": "Hauts-de-France",
    "44": "Grand Est",
    "52": "Pays de la Loire",
    "53": "Bretagne",
    "75": "Nouvelle-Aquitaine",
    "76": "Occitanie",
    "84": "Auvergne-Rhone-Alpes",
    "93": "Provence-Alpes-Cote d'Azur",
}
COLORS = {"weekly_naive": GRAY, "pooled_ridge": GREEN, "regional_ridge": BLUE, "sarima_200": ORANGE}
STYLES = {"weekly_naive": ":", "pooled_ridge": "-.", "regional_ridge": "-", "sarima_200": "--"}
SOURCES = {}
CONTRACTS = []
ORIGIN = pd.Timestamp("2023-01-10T00:00:00Z")


def source(path):
    path = Path(path)
    key = str(path.relative_to(REPO))
    if key not in SOURCES:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        SOURCES[key] = digest.hexdigest()
    return path


def save(fig, name, question, scope, takeaway):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    CONTRACTS.append(
        {
            "figure": name,
            "question": question,
            "scope": scope,
            "takeaway": takeaway,
            "renderer": "Matplotlib, vector PDF",
            "palette": "Okabe-Ito; lines also distinguished by style",
            "missingness": "preserved; eligible rows specified in evidence",
        }
    )


def style(ax, ylabel=None):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#DCE2E6", linewidth=0.6)
    ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel)


def plot_ridge_search(trials_ridge):
    """Show the bounded search and a labelled zoom of the near-optimal penalties."""
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4), layout="constrained")
    for family in ("pooled_ridge", "regional_ridge"):
        rows = trials_ridge.loc[trials_ridge.family.eq(family)].sort_values("alpha")
        for ax in axes:
            ax.semilogx(
                rows.alpha,
                rows.screening_wape,
                marker="o",
                markersize=3,
                color=COLORS[family],
                linestyle=STYLES[family],
                label=LABELS[family],
            )
    for ax in axes:
        ax.axvline(100, color=GRAY, linestyle=":")
        ax.set_xlabel(r"Penalty $\alpha$ (log scale)")
        style(ax, "Screening WAPE (%)")
    axes[0].set_title("Full bounded grid")
    axes[0].legend(fontsize=8)
    axes[0].set_xticks([1e-6, 1e-1, 1e4, 1e9])
    axes[1].set_title("Zoom near the low-error plateau")
    axes[1].set_xlim(1e-6, 1500)
    axes[1].set_ylim(5.09, 5.4)
    axes[1].set_xticks([1e-6, 1e-3, 1, 1000])
    axes[1].text(45, 5.39, "Selected\nalpha = 100", ha="right", va="top", fontsize=8)
    save(
        fig,
        "ridge_search",
        "How sensitive is Ridge to regularization?",
        "16 alphas per family; all regions/years; horizons 1,4,12,24 only",
        "Broad low-penalty plateau; selected alpha follows the declared tie rule.",
    )


def main():
    assert not (ART / "freeze.json").exists(), "Review the narrative after a model freeze"
    FIG.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "legend.fontsize": 9,
            "pdf.fonttype": 42,
            "axes.titlepad": 12,
            "savefig.facecolor": "white",
        }
    )
    # Explicit allow-list: never inspect final_2024 or raw 2024 demand.
    for path in [
        REPO / "configs/regional_release_v2.yaml",
        ART / "development_data.json",
        ART / "ridge_trials.json",
        ART / "ridge_finalists.json",
    ]:
        source(path)
    for path in sorted((REPO / "src/powercast/v2").glob("*.py")):
        source(path)
    snapshot_time = datetime.now(UTC).isoformat()
    with sqlite3.connect(f"file:{ART / 'optuna.sqlite3'}?mode=ro", uri=True) as db:
        db.execute("BEGIN")
        trials = pd.read_sql_query(
            "SELECT t.number,t.state,v.value FROM trials t "
            "LEFT JOIN trial_values v ON t.trial_id=v.trial_id AND v.objective=0 "
            "ORDER BY t.number",
            db,
        )
    trials.to_csv(DATA / "lightgbm_trials_snapshot.csv", index=False)
    complete = trials.loc[trials.state.eq("COMPLETE")].copy()
    hourly = pd.read_parquet(
        source(ART / "development_hourly.parquet"),
        columns=["region_code", "target_ts_utc", "target_load_mw"],
    )
    assert hourly.target_ts_utc.dt.year.max() == 2023
    hourly["month"] = hourly.target_ts_utc.dt.strftime("%Y-%m")
    monthly = hourly.groupby(["region_code", "month"]).target_load_mw.mean().unstack()
    normalized = monthly.div(hourly.groupby("region_code").target_load_mw.mean(), axis=0)
    normalized.to_csv(DATA / "monthly_relative_demand.csv")
    fig, ax = plt.subplots(figsize=(8.2, 3.8), layout="constrained")
    im = ax.imshow(normalized, aspect="auto", cmap="cividis", vmin=0.6, vmax=1.5)
    ax.set_yticks(range(12), [f"{r}  {REGIONS[r]}" for r in normalized.index], fontsize=8)
    ax.set_xticks(np.arange(0, 84, 12), range(2017, 2024))
    ax.set_xlabel("UTC calendar month; ticks mark January")
    fig.colorbar(im, ax=ax, label="Monthly mean / region's 2017-2023 mean", shrink=0.85)
    save(
        fig,
        "demand_seasonality",
        "How do demand levels vary through time?",
        "12 regions; 84 monthly means; observed 2017-2023 hours only",
        "Relative levels reveal seasonal and interannual structure; no causal attribution.",
    )

    summaries, groups, examples, seasons, blocks = [], [], {}, [], {}
    idf_history = {h: [] for h in range(1, 25)}
    reference_cohorts = {}
    for model in ["regional_ridge", *[m for m in LABELS if m != "regional_ridge"]]:
        print(f"Reconciling {model}", flush=True)
        model_groups, model_seasons, model_blocks = [], [], []
        expected = eligible = inputs = predicted = observed = 0
        for year in (2021, 2022, 2023):
            for horizon in range(1, 25):
                path = ART / "predictions" / model / f"{year}_h{horizon:02}.parquet"
                f = pd.read_parquet(source(path))
                if "input_eligible" not in f:
                    features = pd.read_parquet(
                        source(ART / "features" / f"h{horizon:02}.parquet"),
                        columns=["region_code", "target_ts_utc", "input_eligible"],
                    )
                    f = f.merge(
                        features, on=["region_code", "target_ts_utc"], validate="one_to_one"
                    )
                f = f.sort_values(["region_code", "target_ts_utc"]).reset_index(drop=True)
                assert len(f) == 12 * 8760
                assert f.year.eq(year).all() and f.horizon_hours.eq(horizon).all()
                expected_keys = pd.MultiIndex.from_product(
                    [
                        sorted(REGIONS),
                        pd.date_range(f"{year}-01-01", periods=8760, freq="h", tz="UTC"),
                    ],
                    names=["region_code", "target_ts_utc"],
                )
                assert f.set_index(["region_code", "target_ts_utc"]).index.equals(expected_keys)
                cohort = (
                    pd.util.hash_pandas_object(
                        f[
                            [
                                "region_code",
                                "target_ts_utc",
                                "origin_ts_utc",
                                "target_load_mw",
                                "eligible",
                                "input_eligible",
                            ]
                        ],
                        index=False,
                    )
                    .to_numpy()
                    .tobytes()
                )
                digest = hashlib.sha256(cohort).hexdigest()
                if model == "regional_ridge":
                    reference_cohorts[year, horizon] = digest
                else:
                    assert digest == reference_cohorts[year, horizon], (model, year, horizon)
                expected += len(f)
                eligible += int(f.eligible.sum())
                inputs += int(f.input_eligible.sum())
                observed += int(f.target_load_mw.notna().sum())
                predicted += int(np.isfinite(f.loc[f.input_eligible, "prediction_mw"]).sum())
                assert np.isfinite(f.loc[f.eligible, "prediction_mw"]).all()
                g = f.loc[f.eligible].copy()
                g["error"] = g.prediction_mw - g.target_load_mw
                g["ae"], g["se"] = g.error.abs(), g.error**2
                g["actual"] = g.target_load_mw.abs()
                stats = (
                    g.groupby("region_code")
                    .agg(
                        ae=("ae", "sum"),
                        se=("se", "sum"),
                        error=("error", "sum"),
                        actual=("actual", "sum"),
                        n=("error", "size"),
                    )
                    .reset_index()
                )
                stats = stats.assign(year=year, horizon=horizon, model=model)
                model_groups.append(stats)
                g["season"] = g.target_ts_utc.dt.month.map(
                    {
                        12: "Winter",
                        1: "Winter",
                        2: "Winter",
                        3: "Spring",
                        4: "Spring",
                        5: "Spring",
                        6: "Summer",
                        7: "Summer",
                        8: "Summer",
                        9: "Autumn",
                        10: "Autumn",
                        11: "Autumn",
                    }
                )
                ss = g.groupby(["region_code", "season"])[["ae", "actual"]].sum().reset_index()
                model_seasons.append(ss.assign(year=year, model=model))
                g["block"] = (
                    (g.origin_ts_utc - pd.Timestamp("2020-12-28", tz="UTC")) // pd.Timedelta(days=7)
                ).astype(int)
                bs = g.groupby(["block", "region_code"])[["ae", "actual"]].sum().reset_index()
                model_blocks.append(bs.assign(year=year))
                if year == 2023:
                    examples.setdefault(model, []).append(f.loc[f.origin_ts_utc.eq(ORIGIN)])
                if model == "regional_ridge" and year in (2022, 2023):
                    sub = f.loc[f.region_code.eq("11")]
                    if year == 2022:
                        sub = sub.loc[sub.target_ts_utc.ge("2022-10-01")]
                    idf_history[horizon].append(sub)
        detail = pd.concat(model_groups, ignore_index=True)
        aggregate = detail.groupby(["region_code", "year"])[["ae", "actual"]].sum()
        primary = float((100 * aggregate.ae / aggregate.actual).mean())
        manifest = json.loads(source(ART / "predictions" / model / "manifest.json").read_text())
        assert abs(primary - manifest["primary_wape"]) < 1e-9, (model, primary)
        summaries.append(
            {
                "model": model,
                "primary_wape": primary,
                "mae_mw": detail.ae.sum() / detail.n.sum(),
                "rmse_mw": np.sqrt(detail.se.sum() / detail.n.sum()),
                "bias_mw": detail.error.sum() / detail.n.sum(),
                "aggregate_wape": 100 * detail.ae.sum() / detail.actual.sum(),
                "expected": expected,
                "eligible": eligible,
                "input_eligible": inputs,
                "predicted": predicted,
                "forecast_coverage": predicted / inputs,
                "observation_coverage": observed / expected,
            }
        )
        groups.append(detail)
        seasons.append(pd.concat(model_seasons, ignore_index=True))
        blocks[model] = (
            pd.concat(model_blocks)
            .groupby(["block", "year", "region_code"])[["ae", "actual"]]
            .sum()
        )
    summary = pd.DataFrame(summaries).sort_values("primary_wape")
    summary.to_csv(DATA / "model_comparison.csv", index=False)
    detail = pd.concat(groups, ignore_index=True)
    detail.to_csv(DATA / "region_year_horizon_sums.csv", index=False)
    for model in examples:
        examples[model] = pd.concat(examples[model]).sort_values(["region_code", "horizon_hours"])
        examples[model].to_csv(DATA / f"example_{model}.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4.1), layout="constrained")
    ax.barh(
        [LABELS[m] for m in summary.model],
        summary.primary_wape,
        color=[BLUE if m == "regional_ridge" else GRAY for m in summary.model],
        height=0.6,
    )
    for i, value in enumerate(summary.primary_wape):
        ax.text(value + 0.12, i, f"{value:.4f}%", va="center", fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 14)
    ax.set_xlabel("Equal mean region/year WAPE (%) - lower is better")
    style(ax)
    save(
        fig,
        "model_comparison",
        "Which completed candidate has the lowest primary error?",
        "12 regions; validation 2021-2023; all 24 horizons; complete common cohort",
        "Regional Ridge leads completed candidates; unfinished LightGBM excluded.",
    )

    trials_ridge = pd.DataFrame(json.loads((ART / "ridge_trials.json").read_text()))
    trials_ridge.to_csv(DATA / "ridge_trials.csv", index=False)
    plot_ridge_search(trials_ridge)

    fig, ax = plt.subplots(figsize=(7.6, 3.2), layout="constrained")
    ax.scatter(complete.number + 1, complete.value, s=26, color=GRAY, label="Completed trial")
    ax.step(
        complete.number + 1,
        complete.value.cummin(),
        where="post",
        color=BLUE,
        label="Best completed score so far",
    )
    ax.set_xlabel("Trial number (one-based; unfinished trials omitted)")
    style(ax, "Screening WAPE (%)")
    ax.legend()
    save(
        fig,
        "lightgbm_search",
        "What evidence exists from the unfinished search?",
        f"Snapshot: {len(complete)}/40 trials; horizons 1,4,12,24; all regions/years",
        "Screening only; not a full-horizon or protected-test result.",
    )

    detail["wape"] = 100 * detail.ae / detail.actual
    horizon_scores = detail.groupby(["model", "horizon"]).wape.mean().unstack(0)
    horizon_scores.to_csv(DATA / "horizon_wape_equal_region_year.csv")
    fig, ax = plt.subplots(figsize=(7.6, 3.6), layout="constrained")
    for model in COLORS:
        ax.plot(
            horizon_scores.index,
            horizon_scores[model],
            color=COLORS[model],
            linestyle=STYLES[model],
            label=LABELS[model],
            linewidth=1.8,
        )
    ax.set_xticks([1, 4, 8, 12, 16, 20, 24])
    ax.set_xlabel("Forecast horizon (elapsed hours)")
    style(ax, "Mean region/year WAPE (%)")
    ax.legend(ncol=2)
    save(
        fig,
        "horizon_errors",
        "Does model ranking change with forecast distance?",
        "Same 12 regions and 2021-2023 targets, conditioned on each horizon",
        "Horizon diagnostics complement the predeclared overall selection metric.",
    )

    region_h = (
        detail.loc[detail.model.eq("regional_ridge")]
        .groupby(["region_code", "horizon"])
        .wape.mean()
        .unstack()
    )
    fig, ax = plt.subplots(figsize=(8.2, 4.0), layout="constrained")
    im = ax.imshow(region_h, aspect="auto", cmap="cividis")
    ax.set_yticks(range(12), [f"{r}  {REGIONS[r]}" for r in region_h.index], fontsize=8)
    ax.set_xticks([0, 3, 7, 11, 15, 19, 23], [1, 4, 8, 12, 16, 20, 24])
    ax.set_xlabel("Forecast horizon (hours)")
    fig.colorbar(im, ax=ax, label="Mean annual WAPE (%)", shrink=0.85)
    save(
        fig,
        "region_horizon",
        "Where does Regional Ridge have larger relative error?",
        "12 x 24 cells; each averages WAPE equally across 2021,2022,2023",
        "Regional heterogeneity remains visible rather than hidden by demand weighting.",
    )

    ss = (
        pd.concat(seasons)
        .groupby(["model", "region_code", "year", "season"])[["ae", "actual"]]
        .sum()
    )
    ss["wape"] = 100 * ss.ae / ss.actual
    seasonal = (
        ss.groupby(["model", "season"])
        .wape.mean()
        .unstack(0)
        .reindex(["Winter", "Spring", "Summer", "Autumn"])
    )
    seasonal.to_csv(DATA / "seasonal_wape.csv")
    fig, ax = plt.subplots(figsize=(7.6, 3.3), layout="constrained")
    for j, model in enumerate(COLORS):
        ax.bar(
            np.arange(4) + (j - 1.5) * 0.19,
            seasonal[model],
            width=0.18,
            color=COLORS[model],
            label=LABELS[model],
        )
    ax.set_xticks(range(4), seasonal.index)
    style(ax, "Mean region/year WAPE (%)")
    ax.legend(ncol=2)
    save(
        fig,
        "seasonal_errors",
        "How does development error vary by season?",
        "UTC target-month seasons; 2021-2023; all 24 horizons and 12 regions",
        "Season-specific diagnostics do not establish future seasonal reliability.",
    )

    fig, ax = plt.subplots(figsize=(7.6, 3.3), layout="constrained")
    ex = examples["regional_ridge"].loc[lambda f: f.region_code.eq("11")]
    ax.plot(
        ex.horizon_hours,
        ex.target_load_mw,
        color="#202B33",
        linewidth=2.3,
        marker="o",
        markersize=3,
        label="Observed",
    )
    for model in ("regional_ridge", "weekly_naive", "sarima_200"):
        e = examples[model].loc[lambda f: f.region_code.eq("11")]
        ax.plot(
            e.horizon_hours,
            e.prediction_mw,
            color=COLORS[model],
            linestyle=STYLES[model],
            label=LABELS[model],
        )
    ax.set_xlabel("Horizon from 2023-01-10 00:00 UTC (hours)")
    style(ax, "Ile-de-France demand (MW)")
    ax.legend(ncol=2)
    save(
        fig,
        "forecast_example",
        "How close are issued curves to observations?",
        "Fixed example origin 2023-01-10 00:00 UTC; region 11; horizons 1-24",
        "A preselected illustration, not a representative or selection sample.",
    )

    idf = pd.concat(idf_history[24]).loc[lambda f: f.year.eq(2023) & f.eligible].copy()
    idf["error"] = idf.prediction_mw - idf.target_load_mw
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
    axes[0].hexbin(
        idf.target_load_mw, idf.prediction_mw, gridsize=38, mincnt=1, cmap="cividis", bins="log"
    )
    low = min(idf.target_load_mw.min(), idf.prediction_mw.min())
    high = max(idf.target_load_mw.max(), idf.prediction_mw.max())
    axes[0].plot([low, high], [low, high], "--", color=ORANGE, linewidth=1.3)
    axes[0].set_xlabel("Observed demand (MW)")
    axes[0].set_ylabel("Forecast demand (MW)")
    axes[0].set_title("Closeness to the identity line")
    axes[1].hist(idf.error, bins=50, color=BLUE, edgecolor="white", linewidth=0.3)
    axes[1].axvline(0, color=ORANGE, linestyle="--")
    axes[1].set_xlabel("Forecast minus observed (MW)")
    axes[1].set_ylabel("Eligible forecast instances")
    axes[1].set_title("Out-of-sample error distribution")
    save(
        fig,
        "residual_diagnostics",
        "Are errors centred, and where do large misses occur?",
        f"Regional Ridge; region 11; horizon 24; 2023; n={len(idf)}",
        "Density and signed-error shape are diagnostic, not proof of independent errors.",
    )
    residual = idf.set_index("target_ts_utc").error.asfreq("h")
    acf = pd.DataFrame(
        {
            "lag": np.arange(1, 169),
            "correlation": [residual.corr(residual.shift(k)) for k in range(1, 169)],
        }
    )
    acf.to_csv(DATA / "residual_lag_correlations.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.6, 2.6), layout="constrained")
    ax.plot(acf.lag, acf.correlation, color=BLUE)
    ax.axhline(0, color=GRAY, linewidth=0.7)
    ax.set_xticks([1, 24, 48, 72, 96, 120, 144, 168])
    ax.set_xlabel("Residual lag (elapsed hours)")
    style(ax, "Pairwise lag correlation")
    save(
        fig,
        "residual_dependence",
        "Do forecast errors remain temporally dependent?",
        "Region 11; h=24; 2023; exact hourly grid and pairwise nonmissing pairs",
        "Dependence motivates block comparisons; no iid confidence band is asserted.",
    )

    # Independent implementation of the declared paired seven-day bootstrap.
    ref = blocks["regional_ridge"]
    block_ids = sorted(ref.index.get_level_values("block").unique())
    pairs = sorted(
        set(
            zip(
                ref.index.get_level_values("year"),
                ref.index.get_level_values("region_code"),
                strict=True,
            )
        )
    )
    grid = pd.MultiIndex.from_tuples(
        [(b, y, r) for b in block_ids for y, r in pairs], names=["block", "year", "region_code"]
    )
    bootstrap_rows = []
    for model, bs in blocks.items():
        if model == "regional_ridge":
            continue
        joint = bs.rename(columns={"ae": "candidate"}).join(ref.ae.rename("reference"))
        cube = joint[["candidate", "reference", "actual"]].reindex(grid, fill_value=0)
        cube = cube.to_numpy().reshape(len(block_ids), len(pairs), 3)
        rng, draws = np.random.default_rng(42), []
        while len(draws) < 1000:
            sampled = cube[rng.integers(len(cube), size=len(cube))].sum(axis=0)
            if np.all(sampled[:, 2] > 0):
                draws.append(np.mean(100 * (sampled[:, 0] - sampled[:, 1]) / sampled[:, 2]))
        bootstrap_rows.append(
            {
                "model": model,
                "lower_pp": np.quantile(draws, 0.025),
                "upper_pp": np.quantile(draws, 0.975),
                "difference_pp": float(
                    summary.set_index("model").loc[model, "primary_wape"]
                    - summary.set_index("model").loc["regional_ridge", "primary_wape"]
                ),
            }
        )
    boot = pd.DataFrame(bootstrap_rows).sort_values("difference_pp")
    boot.to_csv(DATA / "exploratory_paired_bootstrap.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    for j, row in enumerate(boot.itertuples()):
        ax.plot([row.lower_pp, row.upper_pp], [j, j], color=BLUE, linewidth=2)
        ax.plot(row.difference_pp, j, "o", color=BLUE)
    ax.axvline(0, color=ORANGE, linestyle="--")
    ax.set_yticks(range(len(boot)), [LABELS[m] for m in boot.model])
    ax.invert_yaxis()
    ax.set_xlabel("Candidate minus Regional Ridge WAPE (percentage points)")
    style(ax)
    save(
        fig,
        "paired_comparison",
        "How uncertain are completed development differences?",
        "Paired 7-day origin blocks; all regions/horizons together; 1,000 resamples; seed 42",
        "Exploratory 95% percentile intervals; reused development data, not final inference.",
    )

    # Illustrate the existing interval procedure using OOS 2022/2023 predictions only.
    from powercast.v2.metrics import add_intervals

    calibrated, interval_summaries = [], []
    for horizon, history in idf_history.items():
        f = pd.concat(history).reset_index(drop=True)
        seed, query = f.loc[f.year.eq(2022)], f.loc[f.year.eq(2023)].reset_index(drop=True)
        calibrated_h = add_intervals(query, seed)
        valid = calibrated_h.eligible & calibrated_h.lower_mw.notna()
        c = calibrated_h.loc[valid]
        coverage = c.target_load_mw.between(c.lower_mw, c.upper_mw).mean()
        interval_summaries.append(
            {
                "horizon": horizon,
                "eligible_intervals": len(c),
                "coverage": coverage,
                "width_mw": (c.upper_mw - c.lower_mw).mean(),
            }
        )
        # Reconcile several radii with a direct as-of quantile, independent of rolling code.
        for i in [0, len(query) // 2, len(query) - 1]:
            row = calibrated_h.iloc[i]
            available = f.target_ts_utc + pd.Timedelta(hours=2)
            use = f.eligible & available.le(row.origin_ts_utc)
            use &= available.gt(row.origin_ts_utc - pd.Timedelta(days=90))
            errors = (f.loc[use, "prediction_mw"] - f.loc[use, "target_load_mw"]).abs()
            if len(errors) >= 200:
                q = errors.quantile(0.9, interpolation="higher")
                assert np.isclose(row.upper_mw - row.prediction_mw, q)
        calibrated.append(calibrated_h.loc[calibrated_h.origin_ts_utc.eq(ORIGIN)])
    intervals = pd.DataFrame(interval_summaries)
    intervals.to_csv(DATA / "interval_diagnostic_2023_region11.csv", index=False)
    ci_example = pd.concat(calibrated).sort_values("horizon_hours")
    ci_example.to_csv(DATA / "interval_example.csv", index=False)
    fig, axes = plt.subplots(2, 1, figsize=(7.6, 5.1), layout="constrained")
    axes[0].fill_between(
        ci_example.horizon_hours,
        ci_example.lower_mw,
        ci_example.upper_mw,
        color=BLUE,
        alpha=0.16,
        label="Nominal 90% interval",
    )
    axes[0].plot(
        ci_example.horizon_hours, ci_example.prediction_mw, color=BLUE, label="Regional Ridge"
    )
    axes[0].plot(
        ci_example.horizon_hours,
        ci_example.target_load_mw,
        color="#202B33",
        linestyle="--",
        label="Observed",
    )
    axes[0].set_xlabel("Horizon from 2023-01-10 00:00 UTC (hours)")
    style(axes[0], "Demand (MW)")
    axes[0].legend(ncol=3, fontsize=8)
    axes[1].axhspan(85, 95, color=GRAY, alpha=0.12, label="Predeclared final-gate range")
    axes[1].axhline(90, color=ORANGE, linestyle="--", label="Nominal 90%")
    axes[1].plot(intervals.horizon, 100 * intervals.coverage, color=BLUE, marker="o", markersize=3)
    axes[1].set_ylim(min(80, float(intervals.coverage.min() * 100) - 2), 100)
    axes[1].set_xlabel("Forecast horizon (hours)")
    style(axes[1], "Empirical coverage (%)")
    axes[1].legend(fontsize=8)
    save(
        fig,
        "interval_diagnostic",
        "How does chronological calibration behave in development?",
        "Region 11, 2023; seed from OOS late-2022 predictions; 24 horizons",
        "Development illustration only; not the protected-2024 interval gate.",
    )

    regional = detail.groupby(["model", "region_code", "year"])[["ae", "actual"]].sum()
    regional["wape"] = 100 * regional.ae / regional.actual
    radar = regional.groupby(["model", "region_code"]).wape.mean().unstack(0)
    radar.to_csv(DATA / "regional_wape.csv")
    angles = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    fig, ax = plt.subplots(figsize=(6.5, 5.7), subplot_kw={"projection": "polar"})
    fig.subplots_adjust(left=0.12, right=0.88, top=0.83, bottom=0.21)
    for model in ("regional_ridge", "pooled_ridge", "sarima_200"):
        values = radar[model].to_numpy()
        ax.plot(
            np.r_[angles, angles[0]],
            np.r_[values, values[0]],
            color=COLORS[model],
            linestyle=STYLES[model],
            label=LABELS[model],
        )
    ax.set_xticks(angles, radar.index)
    ax.set_ylim(0, np.ceil(radar[["regional_ridge", "pooled_ridge", "sarima_200"]].max().max()))
    ax.set_title("Region codes; radial distance = WAPE (%)", pad=22)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=8)
    save(
        fig,
        "regional_radar",
        "Do relative regional profiles differ across models?",
        "Per-region WAPE, averaged equally across 2021-2023; all horizons",
        "Lower radius is better; polygon area is not an aggregate performance metric.",
    )

    fig = plt.figure(figsize=(8, 5.2))
    fig.subplots_adjust(left=0.02, right=0.91, top=0.96, bottom=0.08)
    ax = fig.add_subplot(projection="3d")
    ex = examples["regional_ridge"]
    for j, (_region, r) in enumerate(ex.groupby("region_code")):
        ax.plot(
            r.horizon_hours,
            np.full(24, j),
            r.target_load_mw,
            color="#202B33",
            linestyle="--",
            linewidth=0.85,
            label="Observed" if j == 0 else None,
        )
        ax.plot(
            r.horizon_hours,
            np.full(24, j),
            r.prediction_mw,
            color=BLUE,
            linewidth=1.1,
            label="Regional Ridge" if j == 0 else None,
        )
    ax.set_xlabel("Horizon (h)", labelpad=8)
    ax.set_ylabel("Region code", labelpad=8)
    ax.set_zlabel("Demand (MW)", labelpad=8)
    ax.set_yticks(range(12), sorted(REGIONS), fontsize=7)
    ax.set_xticks([1, 6, 12, 18, 24])
    ax.view_init(elev=26, azim=-58)
    ax.legend(loc="upper left")
    save(
        fig,
        "regional_3d",
        "How do regional next-day curves differ at one origin?",
        "Fixed origin 2023-01-10 00:00 UTC; all regions/horizons; categorical region axis",
        "Separate curves, no interpolated regional surface; use 2D plots for precise comparison.",
    )

    weather = json.loads(source(ART / "weather_challenger/comparison.json").read_text())
    weather.pop("audits", None)
    (DATA / "weather_comparison.json").write_text(json.dumps(weather, indent=2) + "\n")
    frozen = (ART / "freeze.json").exists()
    assert not frozen, "Report narrative must be reviewed after a model freeze exists"
    snapshot = {
        "captured_at_utc": snapshot_time,
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
        ).strip(),
        "completed_lightgbm_trials": len(complete),
        "best_screening_wape": float(complete.value.min()),
        "freeze_present": frozen,
        "protected_targets_read_by_builder": False,
        "development_rows": len(hourly),
        "missing_development_targets": int(hourly.target_load_mw.isna().sum()),
        "primary_scores_reconciled": True,
        "common_cohorts_verified": True,
        "interval_quantiles_independently_reconciled": 72,
        "sources_sha256": SOURCES,
    }
    (DATA / "snapshot.json").write_text(json.dumps(snapshot, indent=2) + "\n")
    (DATA / "chart_contracts.json").write_text(json.dumps(CONTRACTS, indent=2) + "\n")
    day = snapshot_time[:10]
    (BASE / "snapshot.tex").write_text(
        f"\\newcommand{{\\SnapshotDate}}{{{day}}}\n"
        f"\\newcommand{{\\SnapshotTime}}{{{snapshot_time[:19].replace('T', ' ')} UTC}}\n"
        f"\\newcommand{{\\StudyTrials}}{{{len(complete)}}}\n"
        f"\\newcommand{{\\StudyBest}}{{{complete.value.min():.4f}}}\n"
    )
    print(summary.to_string(index=False), flush=True)
    print(f"Saved {len(CONTRACTS)} figures and auditable evidence to {BASE}", flush=True)


if __name__ == "__main__":
    main()
