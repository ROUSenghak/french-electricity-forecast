# 3D forecast profiles and regional error radar

The control tower adds optional Plotly views using the existing forecast records. Open
**Regional experiments** or **Regional release v2**, then enable **Show 3D forecast profiles**
or **Show regional error radar** below the linked map and curves. Live pilot offers 3D profiles
when issued forecasts exist. Ordinary 2D curves remain the place to inspect exact timing and
prediction intervals.

## 3D: compare the shape of demand

The axes are forecast horizon (+1 through +24 hours), INSEE region code, and mean hourly demand
in MW. Each region has its own line; region positions are categories, not geographic distance.
Blue solid curves are forecasts and dark dashed curves are observations when supplied by the
research view. The region selected in the sidebar/map is highlighted. Drag to rotate and scroll
or pinch to zoom. Missing hours interrupt a line, including hours absent from the input table.

**Question it answers:** do peaks and troughs line up, and which regions have larger demand?
Perspective can obscure differences, so confirm a suspected mismatch on the 2D curve. The live
3D view contains issued forecasts only; later actuals and intervals remain in the regional view.

**Exercise:** select Bretagne, rotate the view, and find its largest forecast/observation gap.
Use the 2D curve to identify the corresponding target hour and the sign of the error.

## Radar: compare relative errors across regions

Every spoke is a region and every radius is WAPE in percent:

`WAPE = 100 × sum(abs(forecast − observed)) / sum(abs(observed))`

The chart covers the same selected origin and its 24 forecast horizons. All spokes and models
share a zero-based percentage scale. No mixing of MW and percentages or per-model normalization
is applied. The historical explorer allows up to three models; v2 shows the selected candidate.
Smaller radii mean less error. The accompanying table gives region names/codes, WAPE, eligible
hours, expected hours, available records and forecast coverage. Polygon area is not a selection score.

Eligibility is taken from the source cohort before inspecting predictions. An unavailable
prediction on an eligible observation makes that model's regional WAPE unavailable and lowers
forecast coverage. An absent score stays a gap rather than becoming zero. Zero observed demand
has undefined WAPE. A missing forecast record makes the regional score unavailable because its
eligibility cannot be verified. The historical explorer retains its original common cohort; v2 uses the
two-hour availability contract and separately records input eligibility.

**Exercise:** compare Regional Ridge and weekly naïve at three different origins. Does the same
model have the smaller radius in every region each time? Explain why one 24-hour slice cannot
replace the equal-weight regional/year development score or the reserved final evaluation.

## Implementation and verification

`src/powercast/dashboard/perspectives.py` restores the region/horizon grid, computes the display
scores and builds both chart types. The existing historical and v2 workspace renderers call it
with their current origin and region selections. Forecasts with different origins or duplicate
region/horizon identities are rejected.

Run the numerical and existing dashboard regression checks with the platform environment:

```bash
python -m pytest -p no:cacheprovider tests/dashboard/test_perspectives.py \
  tests/dashboard/test_dashboard.py tests/dashboard/test_regional_explorer.py -q
python -m ruff check src/powercast/dashboard tests/dashboard
```

Tests independently reconcile WAPE and coverage, check missing hours/regions, and reject mixed
forecast origins. Browser review screenshots are saved in
`reports/control_tower/perspectives_review` at desktop and mobile widths.
