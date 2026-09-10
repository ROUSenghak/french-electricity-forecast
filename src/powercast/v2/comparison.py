"""Development-only, partition-bounded comparison evidence and Plotly report.

No final loader or freeze is called. Scores are reconciled to canonical feature rows,
and paired bootstrap inputs retain calendar-week, region and year sufficient statistics.
"""

import json
import sqlite3
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from powercast.data.manifest import sha256_file, write_json_atomic
from powercast.v2.evidence import simplicity_key
from powercast.v2.metrics import add_intervals, interval_scores, paired_bootstrap, point_scores
from powercast.v2.protocol import REPORTS, ROOT, protocol, stamp
from powercast.v2.recovery import study_status
from powercast.v2.study import ROW_COLUMNS, verify_feature_cache

KEYS = ["region_code", "origin_ts_utc", "target_ts_utc", "horizon_hours"]


def reconcile(part, canonical):
    """Reject changed cohorts; a missing prediction stays a model failure."""
    if part.duplicated(KEYS).any():
        raise ValueError("Duplicate prediction identities")
    if "input_eligible" not in part:
        part = part.merge(
            canonical[KEYS + ["input_eligible"]], on=KEYS, how="left", validate="one_to_one"
        )
    part = part.sort_values(KEYS).reset_index(drop=True)
    canonical = canonical.sort_values(KEYS).reset_index(drop=True)
    if not part[ROW_COLUMNS].equals(canonical[ROW_COLUMNS]):
        raise ValueError("Prediction cohort differs from the canonical feature partition")
    return part


def sufficient_scores(rows):
    score = point_scores(rows)
    valid = rows.loc[rows.eligible]
    error = valid.prediction_mw - valid.target_load_mw
    return {
        "expected": len(rows),
        "eligible": len(valid),
        "input_eligible": score["input_eligible"],
        "predicted": score["predicted"],
        "observed": int(rows.target_load_mw.notna().sum()),
        "missing_predictions": int((~np.isfinite(valid.prediction_mw)).sum()),
        "absolute_error": float(error.abs().sum()),
        "squared_error": float((error**2).sum()),
        "signed_error": float(error.sum()),
        "absolute_actual": float(valid.target_load_mw.abs().sum()),
    }


def aggregate_scores(frame, by):
    sums = frame.groupby(by, observed=True, dropna=False).sum(numeric_only=True).reset_index()
    complete = sums.missing_predictions.eq(0) & sums.eligible.gt(0)
    sums["wape_percent"] = (100 * sums.absolute_error / sums.absolute_actual).where(complete)
    sums["mae_mw"] = (sums.absolute_error / sums.eligible).where(complete)
    sums["rmse_mw"] = np.sqrt(sums.squared_error / sums.eligible).where(complete)
    sums["bias_mw"] = (sums.signed_error / sums.eligible).where(complete)
    sums["forecast_coverage"] = sums.predicted / sums.input_eligible.replace(0, np.nan)
    sums["observation_coverage"] = sums.observed / sums.expected
    return sums


def paired_blocks(rows, reference):
    valid = rows.eligible & np.isfinite(rows.prediction_mw) & np.isfinite(reference.prediction_mw)
    data = rows.loc[valid, ["region_code", "year", "origin_ts_utc", "target_load_mw"]].copy()
    data["block"] = (
        (data.origin_ts_utc - pd.Timestamp("2020-12-28", tz="UTC")) // pd.Timedelta(days=7)
    ).astype(int)
    data["candidate_error"] = (rows.loc[valid, "prediction_mw"] - data.target_load_mw).abs()
    data["reference_error"] = (reference.loc[valid, "prediction_mw"] - data.target_load_mw).abs()
    data["actual"] = data.target_load_mw.abs()
    return (
        data.groupby(["block", "year", "region_code"], observed=True)[
            ["candidate_error", "reference_error", "actual"]
        ]
        .sum()
        .reset_index()
    )


def bootstrap_from_blocks(blocks):
    sums = blocks.groupby(["block", "year", "region_code"], observed=True).sum().reset_index()
    # Positive pseudo-actuals plus absolute-error sums reproduce the raw paired bootstrap.
    rows = sums.assign(
        eligible=True,
        target_load_mw=sums.actual,
        prediction_mw=sums.actual + sums.candidate_error,
        reference_mw=sums.actual + sums.reference_error,
        origin_ts_utc=pd.Timestamp("2020-12-28", tz="UTC")
        + pd.to_timedelta(sums.block * 7, unit="D"),
    )
    return paired_bootstrap(rows, "prediction_mw", "reference_mw")


def trial_snapshot(output):
    database = output / "optuna.sqlite3"
    if not database.exists():
        return []
    with sqlite3.connect(f"file:{database.resolve()}?mode=ro", uri=True) as db:
        rows = pd.read_sql_query(
            "SELECT t.number,t.state,v.value FROM trials t LEFT JOIN trial_values v "
            "ON t.trial_id=v.trial_id ORDER BY t.number",
            db,
        )
        parameters = pd.read_sql_query(
            "SELECT t.number,p.param_name,p.param_value FROM trial_params p "
            "JOIN trials t ON t.trial_id=p.trial_id",
            db,
        )
        if len(parameters):
            rows = rows.merge(
                parameters.pivot(index="number", columns="param_name", values="param_value"),
                on="number",
                how="left",
            )
    return json.loads(rows.to_json(orient="records"))


def build_comparison(output=ROOT, reports=REPORTS):
    verify_feature_cache(output)
    config = protocol()
    sealed = json.loads((output / "protocol.json").read_text())
    if sealed.get("protocol") != config:
        raise ValueError("Declared protocol differs from the development study")
    years, horizons = config["development"]["validation_years"], config["target"]["horizons"]
    if any(y >= config["development"]["protected_test_year"] for y in years):
        raise ValueError("Comparison may only read development years")
    reports = reports / "development_comparison"
    reports.mkdir(parents=True, exist_ok=True)
    metadata = {
        p.parent.name: json.loads(p.read_text())
        for p in (output / "predictions").glob("*/manifest.json")
    }
    finalists_path = output / "lightgbm_finalists.json"
    finalists = json.loads(finalists_path.read_text()) if finalists_path.exists() else []
    expected = [
        "weekly_naive",
        "pooled_ridge",
        "regional_ridge",
        *config["models"]["classical"],
        *[x["name"] for x in finalists],
    ]
    failures = {n: "No completed prediction manifest" for n in expected if n not in metadata}
    candidates = [n for n in expected if n in metadata]
    if "regional_ridge" not in candidates:
        raise ValueError("Development report requires the regional Ridge reference")
    parts, seasonal, blocks, curves, hashes = [], [], {}, [], {}
    example_year = max(years)
    examples = [pd.Timestamp(f"{example_year}-{m:02}-10", tz="UTC") for m in [1, 4, 7, 10]]
    for h in horizons:
        print(f"Comparison: checking horizon {h}/{max(horizons)}", flush=True)
        frame = pd.read_parquet(output / "features" / f"h{h:02}.parquet", columns=ROW_COLUMNS)
        for y in years:
            canonical = frame.loc[frame.year.eq(y)].copy()
            reference_path = output / "predictions/regional_ridge" / f"{y}_h{h:02}.parquet"
            reference = reconcile(pd.read_parquet(reference_path), canonical)
            for name in candidates:
                if name in failures:
                    continue
                path = output / "predictions" / name / f"{y}_h{h:02}.parquet"
                try:
                    rows = (
                        reference
                        if name == "regional_ridge"
                        else reconcile(pd.read_parquet(path), canonical)
                    )
                    hashes[str(path.relative_to(output))] = sha256_file(path)
                except (OSError, ValueError, KeyError) as exc:
                    failures[name] = str(exc)
                    continue
                for region, group in rows.groupby("region_code", observed=True):
                    parts.append(
                        {
                            "name": name,
                            "region_code": region,
                            "year": y,
                            "horizon_hours": h,
                            **sufficient_scores(group),
                        }
                    )
                for month, group in rows.groupby(rows.target_ts_utc.dt.month):
                    season = {
                        12: "winter",
                        1: "winter",
                        2: "winter",
                        3: "spring",
                        4: "spring",
                        5: "spring",
                        6: "summer",
                        7: "summer",
                        8: "summer",
                        9: "autumn",
                        10: "autumn",
                        11: "autumn",
                    }[month]
                    seasonal.append({"name": name, "season": season, **sufficient_scores(group)})
                blocks.setdefault(name, []).append(paired_blocks(rows, reference))
                example = rows.loc[
                    rows.region_code.eq(config["regions"][0]) & rows.origin_ts_utc.isin(examples)
                ].copy()
                example["name"] = name
                curves.append(example)
    raw = pd.DataFrame(parts)
    raw = raw.loc[~raw.name.isin(failures)].copy()
    seasonal = [row for row in seasonal if row["name"] not in failures]
    raw.to_csv(reports / "partition_scores.csv", index=False)
    primary = aggregate_scores(raw, ["name", "region_code", "year"])
    overall = aggregate_scores(raw, ["name"])
    regional = aggregate_scores(raw, ["name", "region_code"])
    reference_region = regional.loc[regional.name.eq("regional_ridge")].set_index("region_code")
    comparisons, weekly = [], []
    for name in expected:
        if name in failures:
            comparisons.append(
                {
                    "name": name,
                    "eligible_for_selection": False,
                    "primary_wape_percent": None,
                    "forecast_coverage": None,
                    "reason": failures[name],
                    "paired_95_ci": {"lower_pp": None, "upper_pp": None},
                }
            )
            continue
        groups = primary.loc[primary.name.eq(name)]
        score = overall.loc[overall.name.eq(name)].iloc[0]
        complete = (
            score.forecast_coverage == 1
            and groups.wape_percent.notna().all()
            and len(groups) == len(config["regions"]) * len(years)
        )
        paired = pd.concat(blocks[name], ignore_index=True)
        interval = (
            bootstrap_from_blocks(paired) if complete else {"lower_pp": None, "upper_pp": None}
        )
        summed = paired.groupby("block", observed=True)[
            ["candidate_error", "reference_error", "actual"]
        ].sum()
        for block, row in summed.iterrows():
            weekly.append(
                {
                    "name": name,
                    "week": (
                        pd.Timestamp("2020-12-28", tz="UTC") + pd.Timedelta(days=7 * int(block))
                    ).isoformat(),
                    "difference_pp": 100 * (row.candidate_error - row.reference_error) / row.actual,
                }
            )
        by_region = regional.loc[regional.name.eq(name)].set_index("region_code")
        comparisons.append(
            {
                "name": name,
                "specification": metadata[name]["specification"],
                "primary_wape_percent": float(groups.wape_percent.mean()) if complete else None,
                "forecast_coverage": float(score.forecast_coverage),
                "observation_coverage": float(score.observation_coverage),
                "mae_mw": float(score.mae_mw) if complete else None,
                "rmse_mw": float(score.rmse_mw) if complete else None,
                "bias_mw": float(score.bias_mw) if complete else None,
                "aggregate_wape_percent": float(score.wape_percent) if complete else None,
                "eligible_for_selection": bool(complete),
                "reason": None if complete else "Missing forecasts remain on the eligible cohort",
                "paired_95_ci": interval,
                "max_region_relative_degradation": float(
                    (by_region.wape_percent / reference_region.wape_percent - 1).max()
                )
                if complete
                else None,
            }
        )
    eligible = [c for c in comparisons if c["eligible_for_selection"]]
    if not any(c["name"] == "regional_ridge" for c in eligible):
        raise ValueError("Regional Ridge reference has incomplete eligible predictions")
    best = min(c["primary_wape_percent"] for c in eligible)
    leader = min(
        [
            c
            for c in eligible
            if c["primary_wape_percent"] <= best + config["selection"]["tie_tolerance_pp"]
        ],
        key=lambda c: (*simplicity_key(c["specification"]), c["primary_wape_percent"]),
    )
    trials = trial_snapshot(output)
    completed = sum(t["state"] == "COMPLETE" for t in trials)
    ready = (
        completed == config["models"]["lightgbm"]["trials"] and len(finalists) == 3 and not failures
    )
    result = {
        "created_at": stamp(),
        "status": "development_complete" if ready else "development_incomplete",
        "protected_targets_opened": False,
        "method_frozen": False,
        "automatic_promotion": False,
        "leader_among_available": leader["name"],
        "provisional_selected": leader["name"] if ready else None,
        "comparisons": comparisons,
        "failures": failures,
        "completed_trials": completed,
        "required_trials": config["models"]["lightgbm"]["trials"],
        "trials": trials,
        "source_sha256": hashes,
        "report_code_sha256": sha256_file(Path(__file__)),
        "feature_manifest_sha256": sha256_file(output / "features/manifest.json"),
        "protocol_sha256": sha256_file(output / "protocol.json"),
        "scope": {
            "years": years,
            "regions": config["regions"],
            "horizons": horizons,
            "primary": "Equal mean of region/year WAPE percentages",
            "weekly_plot": "Demand-weighted weekly WAPE difference; diagnostic, not primary score",
            "examples": "Region first in protocol; Jan/Apr/Jul/Oct 10 at 00 UTC "
            "in latest validation year; chosen by calendar",
        },
        "study_status": study_status(output),
    }
    for name, data in [
        ("primary_groups", primary),
        ("by_region", regional),
        ("by_horizon", aggregate_scores(raw, ["name", "horizon_hours"])),
        ("region_horizon", aggregate_scores(raw, ["name", "region_code", "horizon_hours"])),
        ("by_season", aggregate_scores(pd.DataFrame(seasonal), ["name", "season"])),
        ("weekly", pd.DataFrame(weekly)),
    ]:
        data.to_csv(reports / f"{name}.csv", index=False)
    # Calibration diagnostics for the currently available leader; all development years
    # concatenate chronologically so rolling history is not reset at New Year.
    interval_rows = []
    for h in horizons:
        rows = pd.concat(
            [
                pd.read_parquet(output / "predictions" / leader["name"] / f"{y}_h{h:02}.parquet")
                for y in years
            ],
            ignore_index=True,
        )
        rows = add_intervals(rows)
        for region, group in rows.groupby("region_code", observed=True):
            residual = (
                group.loc[group.eligible, "prediction_mw"]
                - group.loc[group.eligible, "target_load_mw"]
            )
            interval_rows.append(
                {
                    "region_code": region,
                    "horizon_hours": h,
                    **interval_scores(group),
                    "eligible": int(group.eligible.sum()),
                    "residual_median_mw": float(residual.median()),
                    "residual_p10_mw": float(residual.quantile(0.1)),
                    "residual_p90_mw": float(residual.quantile(0.9)),
                }
            )
    pd.DataFrame(interval_rows).to_csv(reports / "intervals.csv", index=False)
    pd.concat(curves, ignore_index=True).to_csv(reports / "example_curves.csv", index=False)
    write_json_atomic(result, reports / "comparison.json")
    # This is an evidence pointer for the existing API, not a freeze or model package.
    write_json_atomic(result, output / "development_comparison.json")
    render_comparison(result, reports)
    return {
        k: result[k]
        for k in ["status", "leader_among_available", "provisional_selected", "completed_trials"]
    }


def render_comparison(result, directory):
    figures = []

    def chart(title, explanation, figure):
        # Stable identities across figures; default Plotly palettes otherwise change
        # model colours with trace order and repeat after ten regions.
        names = [c["name"] for c in result["comparisons"]]
        identities = dict(zip(names, px.colors.qualitative.Safe, strict=False))
        identities.update(
            dict(zip(result["scope"]["regions"], px.colors.qualitative.Dark24, strict=False))
        )
        for trace in figure.data:
            if trace.type == "scatter" and trace.name in identities:
                trace.line.color = identities[trace.name]
                trace.marker.color = identities[trace.name]
            elif trace.type == "bar" and trace.name in identities:
                trace.marker.color = identities[trace.name]
        figure.update_layout(
            template="plotly_white",
            height=460,
            margin=dict(l=60, r=25, t=55, b=65),
            font=dict(size=13),
            legend=dict(orientation="h", y=-0.25, title_text=""),
        )
        wide = any(t.type == "parcoords" for t in figure.data)
        if wide:
            explanation += " On narrow screens, scroll the chart horizontally to read every axis."
        css = "wide-chart" if wide else "chart"
        figures.append(
            f"<section><h2>{escape(title)}</h2><p>{explanation}</p>"
            + '<div class="chart-scroll" tabindex="0" aria-label="Scrollable chart">'
            + f'<div class="{css}">'
            + figure.to_html(
                full_html=False,
                include_plotlyjs=True if not figures else False,
                config={"responsive": True, "displaylogo": False},
                post_script="""
                if (window.innerWidth < 600) {
                  const gd = document.getElementById('{plot_id}');
                  const count = gd.data.filter(t => t.name && t.showlegend !== false).length;
                  if (count > 3) {
                    gd.style.height = (460 + Math.ceil(count / 2) * 25) + 'px';
                    gd.parentElement.style.height = gd.style.height;
                    return Plotly.relayout(gd, {
                    'legend.entrywidthmode': 'fraction', 'legend.entrywidth': 0.45,
                    'legend.x': 0, 'legend.y': -0.15,
                    'margin.b': 65 + Math.ceil(count / 2) * 25,
                    'height': 460 + Math.ceil(count / 2) * 25
                    });
                  }
                }
                """,
            )
            + "</div></div></section>"
        )

    comparison = pd.DataFrame(result["comparisons"])
    complete = comparison.loc[comparison.eligible_for_selection].sort_values("primary_wape_percent")
    chart(
        "Full-horizon model comparison",
        "Lower WAPE is better. Each region/year has equal weight. Only complete "
        "candidates are ranked; "
        "missing candidates and forecast failures remain in the evidence table below.",
        px.bar(
            complete,
            x="primary_wape_percent",
            y="name",
            orientation="h",
            labels={"primary_wape_percent": "Primary WAPE (%)", "name": "Model"},
        ),
    )
    trials = pd.DataFrame(result["trials"])
    if len(trials):
        trials = trials.loc[trials.state.eq("COMPLETE")].copy()
        chart(
            "LightGBM screening is a separate comparison",
            "Each dot is a completed parameter trial evaluated on horizons 1, 4, 12 and 24. "
            "These screening scores must not be ranked directly against the "
            "full-horizon leaderboard.",
            px.scatter(
                trials,
                x="number",
                y="value",
                labels={"number": "Trial number (starts at zero)", "value": "Screening WAPE (%)"},
            ),
        )
        parameters = [
            "learning_rate",
            "num_leaves",
            "n_estimators",
            "min_child_samples",
            "reg_lambda",
        ]
        if set(parameters).issubset(trials):
            chart(
                "Parameter combinations and their screening errors",
                "Each connected line is one completed trial. Follow a line across the five "
                "parameter axes; colour shows its screening WAPE. These associations are not "
                "isolated effects of a parameter because several parameters change together.",
                px.parallel_coordinates(
                    trials,
                    dimensions=parameters,
                    color="value",
                    color_continuous_scale="Blues",
                    labels={
                        "value": "WAPE (%)",
                        "learning_rate": "Learning rate",
                        "num_leaves": "Leaves",
                        "n_estimators": "Trees",
                        "min_child_samples": "Min leaf rows",
                        "reg_lambda": "L2",
                    },
                ),
            )
    horizon = pd.read_csv(directory / "by_horizon.csv")
    chart(
        "Error across forecast horizons",
        "This view uses aggregate WAPE within each horizon. "
        "Inspect whether an overall improvement also holds at the longer forecasting distances.",
        px.line(
            horizon,
            x="horizon_hours",
            y="wape_percent",
            color="name",
            labels={
                "horizon_hours": "Forecast horizon (hours)",
                "wape_percent": "Aggregate WAPE (%)",
            },
        ),
    )
    grid = pd.read_csv(directory / "region_horizon.csv", dtype={"region_code": str})
    for name in dict.fromkeys(["regional_ridge", result["leader_among_available"]]):
        selected = grid.loc[grid.name.eq(name)]
        chart(
            f"Regional error pattern: {name}",
            "Rows are regions and columns are horizons. "
            "Colour encodes aggregate WAPE for that cell; a low overall score can "
            "conceal local weaknesses.",
            px.imshow(
                selected.pivot(index="region_code", columns="horizon_hours", values="wape_percent"),
                color_continuous_scale="Blues",
                labels={"color": "WAPE (%)"},
                aspect="auto",
            ),
        )
    paired = complete.copy()
    paired["lower"] = paired.paired_95_ci.map(lambda x: x["lower_pp"])
    paired["upper"] = paired.paired_95_ci.map(lambda x: x["upper_pp"])
    paired["mid"] = (paired.lower + paired.upper) / 2
    paired["half"] = (paired.upper - paired.lower) / 2
    fig = px.scatter(
        paired,
        x="mid",
        y="name",
        error_x="half",
        labels={"mid": "WAPE difference vs Ridge (pp)", "name": "Model"},
    )
    fig.add_vline(x=0, line_dash="dash")
    chart(
        "Paired uncertainty in model improvement",
        "Bars show paired 95% bootstrap intervals with "
        "seven-day blocks keeping regions and horizons together. Dots mark interval "
        "midpoints, not point estimates. "
        "Negative values favour the candidate. Development inference is exploratory after tuning.",
        fig,
    )
    weekly = pd.read_csv(directory / "weekly.csv")
    chart(
        "Weekly improvements and regressions",
        "Negative values favour the candidate. These are "
        "demand-weighted weekly differences, so their average is not the equally "
        "weighted primary metric.",
        px.line(
            weekly,
            x="week",
            y="difference_pp",
            color="name",
            labels={"difference_pp": "Weekly aggregate WAPE difference (pp)", "week": "Week (UTC)"},
        ),
    )
    season = pd.read_csv(directory / "by_season.csv")
    chart(
        "Seasonal robustness",
        "Seasonal aggregate WAPE reveals whether a model's average performance "
        "depends strongly on winter or summer. This is diagnostic evidence, not a "
        "new selection rule.",
        px.bar(
            season,
            x="season",
            y="wape_percent",
            color="name",
            barmode="group",
            labels={"wape_percent": "Aggregate WAPE (%)"},
        ),
    )
    examples = pd.read_csv(directory / "example_curves.csv")
    for origin, group in examples.groupby("origin_ts_utc", sort=True):
        actual = group.drop_duplicates("horizon_hours").sort_values("horizon_hours")
        fig = go.Figure(
            go.Scatter(
                x=actual.horizon_hours,
                y=actual.target_load_mw,
                name="Observed",
                line=dict(color="black", width=3),
            )
        )
        for name, curve in group.groupby("name"):
            curve = curve.sort_values("horizon_hours")
            fig.add_scatter(
                x=curve.horizon_hours, y=curve.prediction_mw, name=name, connectgaps=False
            )
        fig.update_xaxes(title="Forecast horizon (hours)")
        fig.update_yaxes(title="Mean demand (MW)")
        chart(
            f"Forecast shape: {origin[:10]}",
            f"Region {result['scope']['regions'][0]}, issued at 00:00 UTC. "
            "Dates were fixed by calendar (10 January, April, July and October), "
            "without inspecting model errors. "
            "Use the legend to isolate curves. These examples do not establish "
            "reliability across all regions.",
            fig,
        )
    intervals = pd.read_csv(directory / "intervals.csv", dtype={"region_code": str})
    if "residual_median_mw" in intervals:
        residual = px.line(
            intervals,
            x="horizon_hours",
            y="residual_median_mw",
            color="region_code",
            labels={
                "residual_median_mw": "Median forecast minus actual (MW)",
                "horizon_hours": "Horizon (hours)",
            },
        )
        residual.add_hline(y=0, line_dash="dash")
        chart(
            "Residual direction by region and horizon",
            "Positive residuals mean overprediction; negative values mean underprediction. "
            "This shows the available leader's median residual. The 10th and 90th percentiles "
            "are saved alongside it for checking the spread of errors.",
            residual,
        )
    fig = px.line(
        intervals,
        x="horizon_hours",
        y="coverage",
        color="region_code",
        labels={
            "coverage": "Observed fraction inside interval",
            "horizon_hours": "Horizon (hours)",
        },
    )
    fig.add_hrect(y0=0.85, y1=0.95, fillcolor="grey", opacity=0.12, line_width=0)
    fig.add_hline(y=0.9, line_dash="dash")
    chart(
        f"Interval calibration: {result['leader_among_available']}",
        "Nominal 90% bands use only prior available out-of-sample errors, a 90-day "
        "window and at least 200 errors. "
        "No pre-2021 seed is assumed, so initial intervals are unavailable. Shading shows 85–95%; "
        "these development diagnostics do not apply the final release gate.",
        fig,
    )
    chart(
        "Uncertainty width",
        "Coverage alone rewards excessively wide bands. Compare width in MW "
        "with the coverage plot; interval score and interval availability are "
        "retained in intervals.csv.",
        px.line(
            intervals,
            x="horizon_hours",
            y="mean_width_mw",
            color="region_code",
            labels={
                "mean_width_mw": "Mean interval width (MW)",
                "horizon_hours": "Horizon (hours)",
            },
        ),
    )
    status = (
        "Development evidence complete; candidate remains provisional"
        if result["provisional_selected"]
        else "Development study unfinished; no model selected"
    )
    table = comparison.copy()
    table["forecast_coverage"] = table.forecast_coverage * 100
    if "reason" in table:
        table["reason"] = table.reason.fillna("Complete")
    evidence_table = (
        table[
            [
                c
                for c in [
                    "name",
                    "primary_wape_percent",
                    "forecast_coverage",
                    "mae_mw",
                    "rmse_mw",
                    "bias_mw",
                    "reason",
                ]
                if c in comparison
            ]
        ]
        .rename(
            columns={
                "name": "Model",
                "primary_wape_percent": "Primary WAPE (%)",
                "forecast_coverage": "Forecast coverage (%)",
                "mae_mw": "MAE (MW)",
                "rmse_mw": "RMSE (MW)",
                "bias_mw": "Bias (MW)",
                "reason": "Status",
            }
        )
        .to_html(index=False, na_rep="Unavailable", float_format=lambda x: f"{x:.3f}", escape=True)
    )
    captured = pd.Timestamp(result["created_at"]).strftime("%d %B %Y, %H:%M UTC")
    text = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Development model
comparison</title>
<style>body{{font-family:system-ui;color:#203447;background:#f5f7fa;margin:0}}
.chart-scroll{{overflow-x:auto}}.wide-chart{{min-width:760px}}
main{{max-width:1160px;margin:auto;padding:28px}}section,header{{background:white;padding:24px;margin-bottom:24px;border-radius:12px}}
p{{max-width:85ch;line-height:1.65}}h1{{font-size:2rem}}h2{{font-size:1.3rem}}.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%}}
td,th{{padding:12px;text-align:left;border-bottom:1px solid
#dfe5ea}}@media(max-width:600px){{main{{padding:10px}}section,header{{padding:12px}}}}
</style></head><body><main><header><h1>Development model comparison</h1><h2>{status}</h2>
<p>Leader among available complete candidates:
<strong>{escape(result["leader_among_available"])}</strong>.
LightGBM screening: {result["completed_trials"]} of {result["required_trials"]} trials complete.
This report neither freezes a method nor accesses protected 2024 targets.</p>
<p>All configured regions; validation years 2021–2023; horizons +1 through +24; demand in MW;
latest demand input at origin minus two hours. Forecast instances may overlap in their target hour.
Primary WAPE = 100 × absolute-error sum / absolute-actual sum per region/year, averaged equally.
Coverage is conditional on required inputs. It is not live job availability.</p>
<p>Snapshot: {escape(captured)}. Expandable legends and hover values support
inspection.</p></header>
{"".join(figures)}<section><h2>Completeness and absolute error evidence</h2><div class="scroll">
{evidence_table}
</div><p>Forecast failures are not dropped. Missing partitions or altered canonical cohorts
invalidate a candidate.
The equally weighted score, aggregate error measures and observation/forecast counts are saved
together.</p></section>
<section><h2>Decision method and next step</h2><p>Expand training from 2017 and validate on later
years with purged boundaries.
Fit preprocessing using training data only. Prefer the simpler complete candidate within 0.01
percentage points
of the lowest primary WAPE. Complete all declared trials and full-horizon candidates before
recording a provisional selection.</p>
<p>Next: complete development, review this evidence, freeze the method, then evaluate 2024 once.
A complex replacement must pass the paired improvement, regional degradation, forecast
completeness and interval gates.
Final gate failure retains experimental shadow status without retuning on 2024.</p>
<h2>Limitations and learning exercise</h2><p>Historical definitive observations and a two-hour
allowance approximate historical availability;
they are not an archive of publication vintages. Search-selected development scores are optimistic
evidence.
This report establishes neither seasonal live reliability nor a completed deployment.</p>
<p>Exercise: find a model with a better overall score but worse performance at one horizon or
season.
Explain why that observation deserves investigation without changing the predeclared selection
metric.</p>
<p>Open questions: does the development winner pass the untouched evaluation, and can the actual
host
meet forecast deadlines with complete source inputs?</p>
<details><summary>Sources and reproducibility</summary><p>Local RTE development feature partitions
and saved model predictions.
comparison.json records source SHA-256 identities, exact cohort scope, trial state and candidate
failures.
CSV files beside this report contain the plotted statistics. Rebuild with <code>python -m
powercast.v2.cli compare</code>.</p></details>
</section></main></body></html>"""
    temporary = directory / "report.html.part"
    temporary.write_text(text)
    temporary.replace(directory / "report.html")
