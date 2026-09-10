"""Source-backed development exploration and durable stage/learning evidence."""

import json

import numpy as np
import plotly.express as px

from powercast.data.manifest import write_json_atomic
from powercast.v2.amendment import final_directory
from powercast.v2.data import prepare_development
from powercast.v2.protocol import REPORTS, ROOT, stamp


def exploration(output=ROOT, reports=REPORTS):
    frame = prepare_development(output)
    reports.mkdir(parents=True, exist_ok=True)
    frame["year"] = frame.target_ts_utc.dt.year
    frame["month"] = frame.target_ts_utc.dt.month
    frame["local_hour"] = frame.target_ts_utc.dt.tz_convert("Europe/Paris").dt.hour
    yearly = (
        frame.groupby(["region_code", "year"], observed=True)
        .agg(
            expected_hours=("target_load_mw", "size"),
            observed_hours=("target_load_mw", "count"),
            mean_mw=("target_load_mw", "mean"),
            minimum_mw=("target_load_mw", "min"),
            maximum_mw=("target_load_mw", "max"),
        )
        .reset_index()
    )
    yearly["observation_coverage"] = yearly.observed_hours / yearly.expected_hours
    yearly.to_csv(reports / "development_data_quality.csv", index=False)
    monthly = (
        frame.groupby(["region_code", "month"], observed=True).target_load_mw.mean().reset_index()
    )
    daily = (
        frame.groupby(["region_code", "local_hour"], observed=True)
        .target_load_mw.mean()
        .reset_index()
    )
    figures = {
        "coverage": px.imshow(
            yearly.pivot(index="region_code", columns="year", values="observation_coverage"),
            zmin=0.99,
            zmax=1,
            labels={"color": "Observed / expected"},
            title="Development observation coverage · gaps retained",
        ),
        "seasonality": px.line(
            monthly,
            x="month",
            y="target_load_mw",
            color="region_code",
            labels={"target_load_mw": "Mean hourly demand · MW"},
            title="Seasonal demand profiles · development only",
        ),
        "daily_profiles": px.line(
            daily,
            x="local_hour",
            y="target_load_mw",
            color="region_code",
            labels={"target_load_mw": "Mean hourly demand · MW"},
            title="Paris civil-hour profiles · development only",
        ),
        "annual_demand": px.line(
            yearly,
            x="year",
            y="mean_mw",
            color="region_code",
            title="Mean demand by region/year · not total consumed energy",
        ),
    }
    fragments = []
    for name, figure in figures.items():
        figure.write_html(reports / f"{name}.html", include_plotlyjs=True)
        fragments.append(
            figure.to_html(full_html=False, include_plotlyjs=True if not fragments else False)
        )
    report = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>Powercast v2 · Development evidence</title></head>"
        "<body style='font-family:system-ui;max-width:1200px;margin:auto;padding:24px'>"
        "<h1>Regional forecasting: development evidence</h1><p>2017–2023 only. "
        "All 12 regions; mean hourly electricity demand in MW. Missing observations remain "
        "missing. The protected 2024 evaluation is separate.</p>"
        + "".join(fragments)
        + "<p>Source: checksum-verified RTE development archive. Processing: "
        "configs/regional_release_v2.yaml and src/powercast/v2. No forecasting reliability "
        "conclusion follows from these descriptive plots.</p></body></html>"
    )
    (reports / "development_exploration.html").write_text(report)
    write_json_atomic(
        {
            "created_at": stamp(),
            "rows": len(frame),
            "regions": int(frame.region_code.nunique()),
            "years": sorted(int(x) for x in frame.year.unique()),
            "missing_observations": int(frame.target_load_mw.isna().sum()),
            "finite_nonnegative_observations": bool(
                (frame.target_load_mw.dropna() >= 0).all()
                and np.isfinite(frame.target_load_mw.dropna()).all()
            ),
            "protected_targets_opened": False,
        },
        reports / "development_exploration.json",
    )


def model_card(output=ROOT, reports=REPORTS):
    reports.mkdir(parents=True, exist_ok=True)
    frozen = json.loads((output / "freeze.json").read_text())
    decision = json.loads((final_directory(output) / "decision.json").read_text())
    primary = decision["primary_wape_percent"]
    reference = decision["reference_wape_percent"]
    primary_text = (
        f"{primary:.4f}%" if primary is not None else "unavailable (incomplete forecasts)"
    )
    reference_text = (
        f"{reference:.4f}%" if reference is not None else "unavailable (incomplete forecasts)"
    )
    (reports / "model_card.md").write_text(f"""# Regional release v2 model card

Selected specification: `{json.dumps(frozen["chosen"]["specification"], sort_keys=True)}`.

Intended use: local electricity-demand shadow forecasts across 12 mainland French regions,
every UTC hour, +1 through +24 hours, in mean hourly MW. No operational demand-control decisions.

Information set: eight known calendar features, seven demand-history features, and region identity.
Latest demand is origin minus two hours. A complete 168-hour history ending there is required.
Preprocessing is fitted on training partitions only. Population and future realized weather
are excluded.

Development: expanding training from 2017, validation years 2021, 2022, 2023. The maximum horizon
is purged at fold boundaries and training labels must be available by the fitted cutoff.
Selection uses equal-weight regional/year WAPE, with the frozen simplicity rule.

Final 2024 primary WAPE: {primary_text}.
Regional Ridge reference: {reference_text}.
Release status: **{decision["status"]}**. Gates: `{json.dumps(decision["gates"])}`.
See `{final_directory(output) / "decision.json"}` for paired block-bootstrap evidence
and regional interval coverage.

Uncertainty: nominal 90% bands use rolling 90-day out-of-sample absolute errors by region/horizon,
minimum 200 eligible residuals. An error enters only after its actual is available. Time-series
dependence means no distribution-free coverage guarantee is claimed.

Limitations: definitive historical labels can differ from provisional operational measurements;
the historical two-hour availability assumption is not a reconstruction of historical retrievals.
Source gaps, sleeping hosts and failed jobs lower operational availability. A seven-day pilot
does not establish seasonal reliability. The operational refit is a distinct artifact using the
frozen specification, and requires prospective performance monitoring.
""")
    (reports / "release_decision.md").write_text(
        "# Frozen 2024 release decision\n\n```json\n"
        + json.dumps(decision, indent=2)
        + "\n```\n\nFailures retain experimental/shadow status; no retuning against 2024.\n"
    )
    if "sensitivity" in decision:
        detail = decision["sensitivity"]
        with (reports / "model_card.md").open("a") as stream:
            stream.write(
                "\n## Source-quality amendment and sensitivity\n\n"
                f"Evaluation identity: `{decision['evaluation_id']}`. "
                f"Evidence directory: `{final_directory(output)}`.\n\n"
                "Primary scoring includes only the documented consolidated boundary exception; "
                "original source statuses and DST missing hours are retained. The original freeze "
                "and failed attempt remain preserved.\n\n"
                f"Definitive-only primary WAPE: "
                f"{detail['definitive_only']['primary_wape_percent']}%. "
                f"Excluded forecast instances: {detail['excluded_forecast_instances']}. "
                f"Gate disagreement: {detail['gate_disagreement']}. "
                "Both views use the same predictions, without refitting "
                "or choosing the better view.\n"
            )
