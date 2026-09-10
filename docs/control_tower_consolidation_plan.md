# Control tower consolidation plan

Prepared September 10, 2026 from the current repository and local release artifacts.
Status: implemented September 10, 2026. See the
[implementation and verification record](control_tower_consolidation_verification.md).
The starting-point inventory below describes the application before consolidation;
the seven-day live observation period remains a separate milestone.

## Outcome

Deliver one understandable electricity-demand control tower. On opening it, a user should
immediately know which model is forecasting, whether they are viewing live or historical
predictions, when the data was updated, and whether the service needs attention.

Keep Python, FastAPI, SQLite, Streamlit and Plotly. Reuse the existing prediction files,
release registry, charts, API routes and tests. This is a product and operational consolidation,
not a new model search or a replacement of the forecasting architecture.

“Finished” has two separate meanings: the consolidated application can be implemented and
verified now; completion of the seven-day pilot requires actual operational evidence. Neither
milestone establishes seasonal reliability or authorizes demand-control decisions.

## Verified starting point

- Live forecasts use the operational LightGBM specification selected as trial 36: 24 pooled
  horizon models, 12 regions, hourly mean demand in MW, demand available through origin minus
  two hours, 15 numeric/calendar inputs plus region identity. Weather and population are not
  inputs to this active release.
- The completed frozen 2024 evaluation has mean regional WAPE 3.6561%, versus regional Ridge
  4.8698%. All declared gates and the definitive-only sensitivity passed. These are historical
  evaluation results, not scores for the operational refit.
- The active release at inspection is
  `f050479dfd8fbde2f6e105e5e40538972e0e5345a118b6f27a3b3f2e7d195510`.
  The pilot started September 10 at 06:00 UTC. At the inspection snapshot, 24 scheduled
  regional jobs had succeeded. Consult current status for subsequent progress.
- Both chosen and reference final prediction files already exist, each with 2,529,792 rows,
  including origin, target, region, horizon, eligibility, prediction, actual and interval fields.
- `dashboard/app.py` defaults to the old Ridge serving replay. `dashboard/live.py` already
  provides live map/curves and a final-evaluation view inside the research workspace.
- The final curve API currently exposes only the chosen model. Final diagnostic routing
  resolves to the chosen directory rather than explicitly resolving a requested final model.
- Historical date controls hard-code January 1 through December 30. The evaluation is defined
  by target year, so available origins and partial boundary curves must instead come from data.
- Live routes exist independently, but the native launcher and Compose readiness check wait
  for the legacy replay readiness endpoint. Regional geometry is also located under experiment
  artifacts. Optional historical assets should not determine whether live forecasts are usable.
- The report index currently puts internal state and JSON ahead of user-facing information.
  Some older documentation describes Ridge as the current platform; it needs historical labels.
- Existing uncommitted work and original/amended scientific evidence must be preserved.

## Proposed navigation

| Primary page | Purpose | Default content |
| --- | --- | --- |
| Live forecasts | Observe current predictions | Active LightGBM release, most recent scheduled origin, regional map and series |
| Historical replay | Explore saved out-of-sample forecasts | Frozen 2024 LightGBM predictions with optional matched Ridge overlay |
| Model performance | Understand accuracy and model selection | Final 2024 result, with separate development and live-performance tabs |
| System health | Understand operation and recovery | Worker, source freshness, scheduled jobs, scoring coverage and pilot evidence |

Keep “Research and archive” secondary. Put the original Ridge serving replay, older experiments,
national specification and dated reports there. Retain their routes and date guards. The archived
Ridge replay may still generate historical forecasts; the new 2024 replay only reads saved evidence.

Provide a compact common header: mode, readable model name, region, forecast origin, latest
available input and short release/evaluation ID. Full identities and technical records belong in
an expandable provenance panel. Model names must come from metadata rather than fixed UI text.

Live forecasts should be the default even when unavailable: show the reason and recovery guidance,
not an automatic switch to an older model. Remember explicit navigation and allow direct links.

## Phase 1 — identity, navigation and startup

1. Replace the default historical landing view with Live forecasts and the navigation above.
   Reuse existing render functions first; split them only where responsibilities require it.
2. Show “LightGBM · active live release” for the verified live package and “LightGBM · frozen
   2024 evaluation” for historical evidence. A shared specification does not imply identical
   fitted artifacts. Label Ridge as the reference or archived model in the appropriate view.
3. Add an application capability response covering live storage/release, historical evidence,
   optional replay and geography. Keep liveness, service readiness, source freshness and worker
   scheduling health distinct. The UI must remain accessible to explain an unavailable model.
4. Update native startup and, later, container readiness to use the appropriate application
   checks. A missing Ridge bundle must not prevent the available live service from opening.
5. Resolve geography through an explicit asset configuration, reusing the checked existing map.
   If geometry is missing, show a regional table and curves with a visible map-unavailable message.

Likely files: `src/powercast/dashboard/app.py`, `dashboard/live.py`, `api/app.py`, `api/live.py`,
`scripts/run_control_tower.py`, and `compose.yaml`.

Acceptance: a fresh browser opens the live workspace; its model identity matches the latest
forecast's release; optional archive failures do not block available live functionality; no
duplicate worker is launched when starting the interface.

## Phase 2 — honest 2024 LightGBM replay

1. Promote the existing final-evaluation explorer into Historical replay. Use
   `final_directory(...)` and its saved chosen/reference prediction files. Do not load the 2026
   operational model to predict 2024, reopen raw targets, refit models or repeat final scoring.
2. Add a final-evidence origin catalogue and explicit model-role resolver. Keep existing routes
   compatible; new read-only final-evidence routes may be separate from development routes.
   Every curve and diagnostic response must identify its evaluation, role and source artifact.
3. Derive origin availability from stored rows. Include year-boundary origins where they exist;
   distinguish a complete 24-horizon curve from a partial curve. Never fabricate missing targets
   or silently truncate the annual report to match a convenient date picker.
4. Default to the chosen LightGBM curve. Offer Ridge as an optional overlay from the same final
   evaluation, joining on region, origin, target and horizon. Reject duplicate keys and expose
   unavailable predictions rather than dropping failures from a comparison.
5. Link the region selector, map selection, origin and horizon controls. Show observed demand,
   forecasts, nominal 90% bands, signed residuals and scoped metrics. Allow hiding actuals and
   intervals. A change of controls must never leave an old curve displayed under a new title.
6. Offer CSV export with scope and identities. Bound API reads with Parquet filtering and cache
   small catalogues by verified artifact identity; avoid loading the entire final dataset on
   every interaction. Cache construction is derivative and must not modify frozen artifacts.

Acceptance: displayed values reconcile exactly to saved evidence; selected/reference routing
cannot silently return the wrong model; first/last origins, DST, partial curves and missing data
are handled explicitly. Browsing replay performs no inference and writes no live forecasts.

Historical revised actuals are the evaluation truth under the documented availability assumption;
they are not evidence of the exact observation vintages available to an operator in 2024.

## Phase 3 — coherent live workspace and forecast history

1. Preserve the linked regional map and demand curve. Label horizon timestamps in UTC, with an
   optional Europe/Paris display. Store/query UTC throughout and disambiguate repeated civil hours.
2. Add bounded browsing of saved live origins and runs so users can revisit yesterday's forecast
   as actuals arrive. Retain origin/run/release identity when refreshing; offer an explicit
   “follow latest” mode. A revised actual must not rewrite the issued prediction or interval.
3. Define latest against the scheduled origin, not only the latest successful record. At a
   missed origin show missing regions and the older forecast's age. Do not combine 12 regions
   from different issuance times into a seemingly current map.
4. Show actuals under an explicit observation-vintage policy: latest known by the displayed
   refresh time, with provisional/revised labels and an option to inspect first available scores.
5. Explain unavailable intervals, immature targets and stale inputs. Null accuracy is “waiting
   for actuals” or “insufficient eligible data”, never zero error or 100% accuracy.
6. Reuse 3D and radar perspectives as optional secondary views. Keep the 2D time series primary.
   Label axes, units, cohort and direction; disclose any radar normalization. Do not mix metrics
   with incompatible units on an unlabeled common scale or infer model rank from polygon area.

Acceptance: map and curve refer to the same origin/horizon; region switching works; saved payload
hashes are unchanged after actual updates and browsing; missing runs cannot look current.

## Phase 4 — performance and release evidence

Separate three tabs, each with its own period, model identity and denominator:

- Final evaluation 2024: the existing decision, primary WAPE, MAE, RMSE, bias, peak errors,
  forecast/observation coverage, interval coverage/width/score and paired bootstrap evidence.
- Development 2021–2023: parameter searches, candidate comparisons and the declared simplicity
  rule. Keep the selection explanation, including why trial 36 was selected despite trial 39's
  slightly lower development error.
- Live performance: prospective forecast/actual pairs, chosen observation-vintage policy,
  sample maturity and job availability. Initially show limited evidence rather than a verdict.

Reuse frozen metric definitions. Distinguish mean regional WAPE from aggregate WAPE and a single
curve's error; never average previously rounded percentages or call WAPE “percent accuracy”.
Support region, horizon, season and week breakdowns where meaningful. Keep forecast instances
separate from unique realized hours. Report counts and eligibility alongside each score.

Keep primary and definitive-only sensitivity results visible with a short explanation of the
24 half-hours / 12 regional hourly targets. Do not select the more favorable cohort. Regional
Ridge overlays use matched final predictions, not an unrelated older replay bundle.

Acceptance: displayed final totals reconcile to the existing decision and diagnostic artifacts;
live totals independently reconcile to saved run/vintage pairs; no live result is mislabeled as
the final 2024 score; no automatic retuning or promotion is introduced.

## Phase 5 — readable health and reports

1. Replace the index's raw JSON-first layout with a plain-language summary, active model,
   latest forecast time, scheduled-job coverage, source age, worker heartbeat, pilot progress
   and links to the dashboard and reports. Make the dashboard address configurable; do not
   assume every deployed reader can reach the host's localhost address.
2. Make final evaluation, operational training, packaging and pilot distinct status steps.
   A completed final-fit counter must not imply an ongoing operational refit is complete.
3. Separate current failures from historical attempts. Preserve old errors and annotate recovery
   timestamps. Give failures a stage, last attempt, effect, retry state and appropriate action.
   Log future attempts with explicit boundaries so an old traceback is not mistaken for a new one.
4. Distinguish demand fetch failure from an unavailable consolidated-revision or weather source.
   Refresh success alone is not evidence that the required input cutoff is satisfied.
5. Count scheduled jobs including downtime; normalize UTC identities when comparing stored
   attempts and forecasts. Preserve attempts and do not backdate forecasts. Distinguish elapsed
   seven-day window, accounted jobs, successful jobs and scored mature forecasts.
6. Keep timestamp/stale warnings and atomic report writes. Reports should remain understandable
   if the worker, runner or API stops. Plan a documented report-refresh lifecycle independent of
   long research training; avoid multiple competing generators overwriting each other's output.
7. Keep JSON downloadable under technical details. Classify old PDFs and notebooks as dated
   snapshots. Update source generators and links, not only generated HTML that will be overwritten.

Acceptance: a user can identify current model, stage and next action without reading JSON;
stopped services and stale reports cannot appear healthy; historical failures remain recoverable.

## Phase 6 — documentation and repository organization

Make README the single entry point with links to using the dashboard, the architecture, scientific
method, final results and operations runbook. Update `docs/control_tower.md` to explain current
navigation and relocate its old replay-specific narrative behind a clear historical link.
Keep `docs/control_tower_next_release.md` as a dated roadmap and point to this consolidation plan.

Publish a concise model guide answering: which model is live, why Ridge remains, what each feature
group means, why calibration and refitting are separate, and why historical/live scores differ.
Document native start/status/stop/resume, report refresh, backup/restore and rollback. Distinguish
memory suspension from checkpoint restart and their consequences after reboot or data changes.

Inventory canonical maintained source, research code, generated outputs, immutable evidence and
legacy work. Investigate apparent duplicate files before classifying or removing anything. Avoid
moving/deleting checksum-bound artifacts or performing a broad repository restructure. Preserve
the isolated 2026 case study, original national specification, original freeze and all amendments.

Container portability requires explicit provisioning of the active release, live storage,
scientific evidence and geography; the current native pilot's runtime is not automatically present
in a fresh Docker named volume. Verify dependency and artifact identities inside the container.
Document Linux execution and actual container results only when executed.

Acceptance: current instructions do not call Ridge the active model, training pending, or 2024
unscored; historical documents are labeled; a second reader can locate each authoritative artifact.

## Phase 7 — verification and controlled rollout

Implement in small reviewable increments: navigation/identity, final replay, live history,
performance, health/reports, then documentation and operational packaging. Add fixtures before
API contract changes. Share presentation helpers without modifying frozen scientific functions.

| Checks | Required evidence |
| --- | --- |
| Routing and identity | Live uses active manifest; final chosen/reference are explicit; archive remains Ridge |
| Replay correctness | Saved-value parity, origin catalogue, partial boundaries, DST, missing inputs/actuals, no writes |
| Metrics | Independent matched-cohort calculations, coverage denominators, interval availability, vintage handling |
| Interface | Streamlit reruns, linked controls, refresh, clear unavailable states, correct default navigation |
| Browser | Desktop/mobile screenshots, no overflow or JS errors, map selection, toggles, CSV and deep links |
| Service failures | Missing archive, geometry, active package, API outage, stale worker and delayed source |
| Data integrity | Frozen evidence and issued payload hashes before/after; no raw target or model changes |
| Engineering | Maintained-code lint, focused/regression suites, package build, launcher lifecycle |
| Operations | Backup/restore, existing single-worker lock, missed-origin handling, controlled restart and rollback |

Use `tests/dashboard/`, `tests/api/`, and the existing v2 tests in `tests/models/`. Update tests
that assume Ridge is the landing page to select archive replay explicitly; retain their original
prediction assertions. Run fault injection against temporary databases and synthetic releases,
never the collecting pilot. Report timeouts, unavailable optional archives and container limits
explicitly rather than claiming an unrestricted green suite.

The active manifest fingerprints several scientific modules. Do not alter or rehash them to make
a UI change pass integrity checks. If a necessary serving change crosses that boundary, prepare a
separate reviewed package with provenance and reference parity; retain the original evaluation
and release. Prefer API/dashboard/report-only changes for this consolidation.

Stage API/UI changes against isolated test state and the same read-only artifacts. Restart only
the relevant interface services when verified; the worker should continue issuing forecasts.
If a worker restart becomes necessary, record it and account for scheduled origins. Preserve the
current pilot start and history. Back up runtime data before any required migration.

## Definition of done

- A new user lands on current LightGBM live forecasts and sees an understandable model identity.
- Historical replay opens frozen 2024 LightGBM evidence with a correct optional Ridge comparison.
- Live, final evaluation, development and archived evidence are visibly distinct everywhere.
- Saved live forecasts can be revisited and compared with explicitly versioned actuals.
- Metrics, uncertainty, freshness, missing data and pilot denominators reconcile to their sources.
- Reports and documentation share one current narrative and preserve dated historical evidence.
- Relevant tests/build/browser checks pass with remaining environmental limitations recorded.
- The local pilot remains observable; its seven-day collection is marked complete only when the
  recorded conditions are met. Product consolidation may finish before this observation period.

Out of scope: new hyperparameter searches, weather/population model promotion, new final-test
selection, public hosting, automatic model promotion and electricity-control decisions.

## Teaching delivered with each increment

Every implementation handoff includes what changed, why it is appropriate, how it was verified
and one small exercise. Examples: identify a live release versus an evaluation artifact; trace a
2024 curve back to its saved rows; compute WAPE from one matched cohort; explain why a failed job
counts even without a prediction; show how a later actual can change a score without changing
the issued forecast. End with the current milestone and any work still pending.
