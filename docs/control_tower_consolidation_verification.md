# Control tower consolidation verification

Implementation date: September 10, 2026. This is a dated verification record; use
[System health](http://127.0.0.1:8501/?page=health) and the
[status report](../reports/regional_release_v2/index.html) for current operation.

The control tower now opens on the active LightGBM live release. Historical replay reads
the frozen 2024 LightGBM predictions, with an optional matched regional Ridge overlay.
Development, final evaluation, prospective live results and the original replay are separate.
No additional model search, final evaluation or operational refit was required for this change.

## Implemented scope

| Plan phase | Delivered behavior | Main implementation |
| --- | --- | --- |
| Identity and startup | Live default, direct navigation links, manifest labels, optional archive/map availability | `dashboard/app.py`, `api/app.py`, native launcher and Compose health check |
| Historical replay | Verified chosen/reference routing, saved-value reads, actual origin catalogue, partial boundary curves and scoped CSV | `api/exploration.py`, `dashboard/workspaces.py` |
| Live history | One scheduled origin across regions, saved-origin browsing, first/latest actual vintages, missing and immature values | Read-only SQLite exploration and linked map/series; optional existing 3D/radar views |
| Performance | Separate final/development/live cohorts, matched reference metrics, residual and interval diagnostics | Existing frozen metrics and evidence, explicit model-role API routing |
| Health and reports | Human overview, heartbeat/source/job coverage, explicit recovery evidence, collapsed audit records, independent refresh process | `v2/status_view.py`, `v2/reporting.py`, reporter script and worker-attempt log boundaries |
| Organization | Current runbook, model/feature guide, repository inventory, labeled baseline archive | README and `docs/`; immutable artifacts retained in place |
| Rollout | Interface restarted, reporter separated from training, existing worker retained | Native process receipt and verification artifacts |

The retired training runner no longer owns report refresh. The worker retained PID 62731
through rollout; the API/UI and reporter have their own lifecycle. A process ID is only a
dated receipt, so inspect the command and current health before using it operationally.

## Executed verification

The broad available-data run passed **177 tests**, excluding eight selected tests. Two of those
eight were optional-asset availability tests and were run separately: **2 passed**. The other
six depend on historical repository datasets/artifacts and were excluded from this run.
This is not a claim that every repository test ran. Earlier focused API, dashboard and v2
regressions also passed. After the final health/recovery changes, **13 focused tests passed**.
After refining map callbacks, the dashboard/API/operational regression run passed **38 tests**.

The broad command was:

```sh
python -m pytest -q --disable-warnings -k 'not test_repository_archive_verifies_every_2016_2024_dst_transition and not optional and not test_saved_benchmark_metrics_reconcile_with_predictions'
```

Focused tests exercise explicit model roles, saved prediction parity, corrupt-artifact rejection,
boundary origins, first/latest actual vintages, maturity and coverage, immutable forecast payloads,
unavailable archives, launcher shutdown/worker ownership, backup/restore, normalized job timestamps,
and stale reports. Synthetic tests never inject failures into the collecting pilot.

Maintained source, tests and scripts passed Ruff lint and formatting checks. Wheel and source
distribution builds completed. Browser checks cover the four primary workspaces at 1440 px and
390 px, direct links, linked region controls, reference/actual/interval toggles, CSV scope and
saved live history. Generated report checks cover readable layout, collapsed audit details,
one snapshot identity and stale-age warnings. Logs and machine-readable receipts are in
[the verification directory](../reports/regional_release_v2/verification/consolidation/).

The integrity receipt compares the original freeze, amendment, decision and both final prediction
files with hashes captured before implementation. It also verifies the active package, dependency
versions and fingerprinted serving code, and checks that all 24 previously saved regional forecast
payloads are unchanged. New forecasts can be appended while these checks run.

## Limits and continuing operation

- Docker is not installed on this host. Container builds/startup and Linux CI execution were not
  performed here. Existing CI configuration is not evidence that CI has executed these changes.
- A supplementary rescan of every historical development artifact was stopped after more than
  16 minutes of file I/O. The completed core integrity checks cover the frozen final evidence,
  active package and issued forecasts; this is not a claim of a completed whole-archive rescan.
- Browser automation used standalone Playwright and installed Chrome because the in-app browser
  runtime was unavailable. Screenshots and interaction results document the actual checks.
- The seven-day pilot started September 10 at 06:00 UTC. Its earliest full elapsed window is
  September 17 at 06:00 UTC, subject to recorded job and observation evidence. It is still collecting.
- The application requires the prepared runtime/release assets. A fresh Docker volume does not
  automatically contain the native Mac's package or history. Follow the provisioning runbook.
- No boot-time service manager was installed. The Mac must remain online and awake; downtime
  remains visible in the scheduled-job denominator. The UI refresh button fetches a new snapshot.

## Learning exercise

Open Historical replay and enable the Ridge comparison. Both curves use the same saved origin,
target, region and horizon. Then open Live forecasts and inspect its release ID: its fitted model
is a later operational refit, so the frozen 2024 score does not measure today's live accuracy.
Choose one saved live origin and change the actual-vintage policy. Explain why the observed value
and score may change while the issued forecast remains identical.
