"""Current evidence index and dated reports; historical findings remain historical."""

import html
import json
import os
import re
from pathlib import Path

from powercast.data.manifest import sha256_file, write_json_atomic
from powercast.v2.amendment import NAME, final_directory
from powercast.v2.pilot import pilot_evidence
from powercast.v2.protocol import REPORTS, ROOT, stamp
from powercast.v2.recovery import study_status
from powercast.v2.runtime import runtime_path
from powercast.v2.status_view import operational_status


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else None


def snapshot(output=ROOT, runtime=None):
    destination = final_directory(output)
    decision = read_json(destination / "decision.json")
    approval = read_json(output / NAME)
    process = study_status(output)
    if approval and process.get("started_at", "") < approval["created_at"]:
        process = {"state": "pending", "stage": "amended_final_evaluation"}
    current_stage = process.get("stage", "not_started")
    pipeline = read_json(output / "pipeline_status.json") or {}
    if decision:
        status = "Final evaluation complete: " + decision["status"]
        if pipeline.get("stage"):
            status += f" · {pipeline['stage']}: {pipeline.get('state', 'unknown')}"
    elif process.get("state") == "running":
        status = "Running: " + current_stage
    elif approval and (destination / "data_audit.json").exists():
        status = "Amended data audit passed; final evaluation " + process.get("state", "pending")
    elif approval:
        status = "Amendment sealed; data audit pending"
    else:
        status = "Final evaluation blocked by original source-quality policy"
    root = runtime or runtime_path()
    active = read_json(root / "registry/active.json")
    fit = read_json(destination / process.get("role", "chosen") / "training_status.json")
    operations = operational_status(root)
    if pipeline.get("stage") == "shadow_worker" and not operations["worker_alive"]:
        status = "Live worker heartbeat stale or absent; inspect System health"
    return {
        "operations": operations,
        "generated_at": stamp(),
        "status": status,
        "development": "Complete; 2021–2023 results are historical selection evidence",
        "process": process,
        "pipeline": pipeline,
        "fit_progress": fit,
        "original_freeze_sha256": sha256_file(output / "freeze.json")
        if (output / "freeze.json").exists()
        else None,
        "amendment_id": approval["amendment_id"] if approval else None,
        "evaluation_directory": str(destination),
        "final_evaluation": decision,
        "data_audit": read_json(destination / "data_audit.json"),
        "original_failed_attempt": "Preserved historical record; not the current amended attempt",
        "active_release": active,
        "pilot": "Not launched"
        if not active
        else "Inspect live health and actual scheduled-job evidence",
        "seven_days": pilot_evidence(root),
    }


def atomic_text(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    import threading

    temporary = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.part")
    temporary.write_text(value)
    temporary.replace(path)


def page(title, body, *, refresh=False):
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        + ("<meta http-equiv='refresh' content='30'>" if refresh else "")
        + f"<title>{html.escape(title)}</title>"
        "<style>body{font:16px system-ui;color:#203447;margin:0;padding:20px;line-height:1.6}"
        "main{max-width:1100px;margin:auto}table{border-collapse:collapse;width:100%}"
        "td,th{padding:10px;text-align:left;border-bottom:1px solid #ddd}"
        ".scroll{overflow:auto}pre{white-space:pre-wrap;overflow-wrap:anywhere}a{color:#1459a0}"
        ".warning{color:#8a3e00}h1{font-size:1.6rem}</style></head><body><main>"
        + body
        + "</main></body></html>"
    )


def refresh_reports(output=ROOT, reports=REPORTS, runtime=None, *, decorate=False):
    import fcntl

    reports.mkdir(parents=True, exist_ok=True)
    with (reports / ".refresh.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        return _refresh_reports(output, reports, runtime, decorate=decorate)


def _refresh_reports(output, reports, runtime, *, decorate=False):
    value = snapshot(output, runtime)
    reports.mkdir(parents=True, exist_ok=True)
    write_json_atomic(value, reports / "current_status.json")
    escaped = html.escape(value["status"])
    progress = value["fit_progress"] or {}
    if value["active_release"]:
        operations = value["operations"]
        fit_text = (
            f"Live model: {operations.get('model') or 'unknown'} · "
            f"latest saved origin: {operations.get('latest_origin') or 'none'} · "
            + (
                "worker heartbeat current"
                if operations["worker_alive"]
                else "worker heartbeat stale or absent"
            )
        )
    elif value["final_evaluation"]:
        fit_text = "Historical evaluation finished · operational preparation is a separate stage"
    else:
        fit_text = (
            f"Final evaluation {value['process'].get('role', 'chosen')}: "
            f"{progress['completed_fits']}/{progress['total_fits']} horizon checkpoints"
            if progress
            else "No completed final fit checkpoints yet"
        )
    status = (
        f"<strong>{escaped}</strong><br>{html.escape(fit_text)} · "
        f"Snapshot: <time id='snapshot'>{html.escape(value['generated_at'])}</time> · "
        "<a target='_top' href='index.html'>Current release evidence</a>"
        "<span id='age' class='warning'></span>"
        "<script>function age(){const s=(Date.now()-Date.parse("
        "document.getElementById('snapshot').textContent))/1000;"
        "document.getElementById('age').textContent=s>120?' — This status snapshot is stale; "
        "check the worker/process before assuming progress.':'';}"
        "age();setInterval(age,10000);</script>"
    )
    atomic_text(
        reports / "current_status.html", page("Current release status", status, refresh=True)
    )
    links = [
        ("development_comparison/report.html", "Development model comparison · 2021–2023"),
        ("development_exploration.html", "Development data exploration · 2017–2023"),
        ("annual_demand.html", "Historical annual demand"),
        ("seasonality.html", "Historical seasonality"),
        ("final_evaluation.html", "Final evaluation and sensitivity"),
        ("amendment_and_learning.md", "Amendment, methods and learning notes"),
        ("report_inventory.json", "Report inventory and freshness classification"),
    ]
    body = (
        "<h2>Evidence library</h2><p>Development is complete. "
        "The original source-validation failure is preserved as history. "
        "The amended 2024 evaluation has a separate identity. A completed evaluation is distinct "
        "from an activated package or a seven-day live pilot.</p><ul>"
        + "".join(f"<li><a href='{url}'>{label}</a></li>" for url, label in links)
        + "</ul><details><summary>Technical evidence and source audit</summary><pre>"
        + html.escape(
            json.dumps(
                {
                    k: value[k]
                    for k in ["amendment_id", "data_audit", "active_release", "pilot", "seven_days"]
                },
                indent=2,
            )
        )
        + "</pre></details>"
    )
    body = readable_overview(value).replace("</h1>", "</h1>" + status, 1) + body
    atomic_text(reports / "index.html", page("Powercast release evidence", body, refresh=True))
    final_report(value, reports)
    if decorate:
        decorate_reports(reports)
    return value


def readable_overview(value):
    operations = value["operations"]
    audit = value["seven_days"]
    active = value["active_release"]
    url = os.environ.get("POWERCAST_DASHBOARD_URL", "http://127.0.0.1:8501")
    from urllib.parse import urlparse

    dashboard = (
        f"<p><a href='{html.escape(url, quote=True)}'>Open the visual control tower</a> · "
        "Live forecasts, historical replay, model performance and system health</p>"
        if urlparse(url).scheme in {"http", "https"}
        else ""
    )
    availability = audit.get("availability_due_so_far")
    display = "Waiting for scheduled jobs" if availability is None else f"{availability:.1%}"
    rows = [
        (
            "Active live model",
            {"lightgbm": "LightGBM"}.get(
                operations.get("model"), operations.get("model") or "No active model"
            ),
        ),
        (
            "Latest saved forecast origin (UTC)",
            operations.get("latest_origin") or "No forecast yet",
        ),
        ("Regions at that origin", f"{operations['latest_regions']} / 12"),
        (
            "Worker",
            "Heartbeat current" if operations["worker_alive"] else "Heartbeat stale or absent",
        ),
        ("Successful scheduled jobs", display),
        (
            "Accounted / due jobs",
            f"{audit.get('accounted_jobs', 0)} / {audit.get('jobs_due_so_far', 0)}",
        ),
        ("Pilot evidence", audit.get("status", "not_started").replace("_", " ")),
    ]
    phase = (
        "Live pilot collecting evidence"
        if active and operations["worker_alive"]
        else "Check operational readiness"
    )
    action = (
        "Keep the worker running and follow actuals as they arrive. "
        "Seven-day collection and seasonal reliability are separate milestones."
        if active and operations["worker_alive"]
        else "Open System health. Check the worker, active release and runtime "
        "before assuming forecasts are current."
    )
    body = "<h1>Powercast · current operating status</h1>" + dashboard
    body += "<h2>" + phase + "</h2><p>" + action + "</p><table>"
    body += "".join(
        "<tr><th>" + html.escape(k) + "</th><td>" + html.escape(str(v)) + "</td></tr>"
        for k, v in rows
    )
    body += "</table><h2>Completed scientific evidence</h2>"
    decision = value["final_evaluation"]
    if decision:
        body += (
            f"<p>Final 2024 mean regional WAPE: <strong>"
            f"{decision['primary_wape_percent']:.4f}%</strong>. "
            "This is historical accuracy, not the live pilot score.</p>"
        )
    else:
        body += "<p>Final evaluation is not complete. No final score is available.</p>"
    if operations["freshness"]:
        age = max(r["age_hours"] for r in operations["freshness"])
        body += (
            f"<p>Oldest latest regional demand input: {age:.1f} hours at this snapshot. "
            "Required cutoff: origin minus two hours; "
            "full input windows are checked at issuance.</p>"
        )
    if operations["source_jobs"]:
        body += (
            "<details><summary>Recent source attempts and historical failures</summary><pre>"
            + html.escape(json.dumps(operations["source_jobs"], indent=2))
            + "</pre></details>"
        )
    return body


def final_report(value, reports):
    decision = value["final_evaluation"]
    import hashlib

    fingerprint = hashlib.sha256(json.dumps(decision, sort_keys=True).encode()).hexdigest()
    cached = read_json(reports / "final_evaluation.render.json")
    if (
        decision
        and cached
        and cached.get("decision_sha256") == fingerprint
        and (reports / "final_evaluation.html").exists()
    ):
        return
    body = (
        "<h1>Final evaluation · 2024 UTC</h1>"
        "<p><a href='index.html'>Current release evidence</a></p>"
    )
    body += (
        '<iframe title="Current execution status" src="current_status.html" '
        'style="width:100%;height:170px;border:0"></iframe>'
    )
    body += "<p>" + html.escape(decision["status"] if decision else value["status"]) + "</p>"
    if not decision:
        body += (
            "<p>No final score is available. "
            "Development WAPE must not be presented as final or live accuracy.</p>"
        )
    else:
        import pandas as pd
        import plotly.express as px

        sensitivity = decision.get("sensitivity", {})
        rows = []
        for cohort, result in [
            ("Primary eligible targets", sensitivity.get("primary", decision)),
            ("Definitive targets only", sensitivity.get("definitive_only", {})),
        ]:
            if result:
                rows.extend(
                    [
                        {"Cohort": cohort, "Model": model, "WAPE (%)": result.get(key)}
                        for model, key in [
                            ("LightGBM trial 36", "primary_wape_percent"),
                            ("Regional Ridge", "reference_wape_percent"),
                        ]
                    ]
                )
        frame = pd.DataFrame(rows)
        body += "<div class='scroll'>" + frame.to_html(index=False, na_rep="Unavailable") + "</div>"
        fig = px.bar(
            frame,
            x="Cohort",
            y="WAPE (%)",
            color="Model",
            barmode="group",
            title="Same forecasts; two predeclared scoring cohorts",
        )
        body += fig.to_html(full_html=False, include_plotlyjs=True)
        directory = Path(value["evaluation_directory"])
        for filename, x, y, title in [
            ("by_horizon_hours.csv", "horizon_hours", "wape_percent", "Error by horizon"),
            ("by_region_code.csv", "region_code", "wape_percent", "Error by region"),
            (
                "intervals_by_region_code.csv",
                "region_code",
                "coverage",
                "Nominal 90% interval coverage",
            ),
        ]:
            path = directory / "chosen" / filename
            if path.exists():
                data = pd.read_csv(path, dtype={"region_code": str})
                if x in data and y in data:
                    figure = px.bar(data, x=x, y=y, title=title)
                    body += figure.to_html(full_html=False, include_plotlyjs=False)
        body += (
            "<h2>Release decision and sensitivity</h2><pre>"
            + html.escape(json.dumps(decision, indent=2))
            + "</pre>"
        )
    body += (
        "<p>Historical observations are revised measurements "
        "with an assumed two-hour availability delay. "
        "They do not reconstruct historical live retrievals. "
        "Consolidated boundary records retain their labels; "
        "DST gaps remain missing. Nominal 90% intervals have no claimed "
        "distribution-free time-series guarantee.</p>"
    )
    atomic_text(
        reports / "final_evaluation.html",
        page("Final evaluation 2024", body, refresh=not bool(decision)),
    )
    if decision:
        write_json_atomic(
            {"decision_sha256": fingerprint, "generated_at": stamp()},
            reports / "final_evaluation.render.json",
        )


def decorate_reports(reports):
    inventory = []
    # Published historical pages keep their plots and receive a current-status frame.
    paths = sorted(reports.glob("*.html")) + sorted(
        (reports / "development_comparison").glob("report.html")
    )
    for path in paths:
        if path.name in {"index.html", "current_status.html", "final_evaluation.html"}:
            continue
        text = path.read_text()
        original_digest = sha256_file(path)
        if 'id="powercast-current-status"' not in text:
            archive = reports / "archive" / "before_source_amendment" / path.relative_to(reports)
            if not archive.exists():
                atomic_text(archive, text)
            url = os.path.relpath(reports / "current_status.html", path.parent)
            banner = (
                '<iframe id="powercast-current-status" title="Current release status" '
                f'src="{url}" style="width:100%;height:170px;border:0;display:block"></iframe>'
            )
            text = re.sub(r"(<body[^>]*>)", lambda m, banner=banner: m[0] + banner, text, count=1)
            text = text.replace(
                "Next: complete development, review this evidence, "
                "freeze the method, then evaluate 2024 once.",
                "Development and the original freeze are complete. "
                "Follow the current release evidence link for the amended final evaluation "
                "and pilot status.",
            )
            text = text.replace(
                "Development evidence complete; candidate remains provisional",
                "Completed development selection evidence · final release status shown above",
            )
            text = text.replace(
                "does the development winner pass the untouched evaluation",
                "does the frozen candidate pass the amended final evaluation",
            )
            atomic_text(path, text)
        inventory.append(
            {
                "path": str(path),
                "classification": "historical development evidence with current status link",
                "sha256": sha256_file(path),
                "before_refresh_sha256": original_digest,
            }
        )
    write_json_atomic(
        {
            "reviewed_at": stamp(),
            "reports": inventory,
            "archives": "Dated evidence is preserved, not presented as a current execution claim",
        },
        reports / "report_inventory.json",
    )
