# Dataset documentation

Current source-quality policy and execution evidence are in the
[amendment guide](../source_quality_amendment.md) and
[release index](../../reports/regional_release_v2/index.html).
The existing PDF is a dated reference and predates the boundary-record amendment.


Read the [dated dataset PDF snapshot](../../output/pdf/project_dataset_documentation.pdf) or edit
[validation_layers.md](validation_layers.md).

The PDF has two explicitly separated parts:

- **Part A, 12 pages:** the regional v2 four-layer validation guide, with concrete
  checks, failure dispositions, implementation references and learning examples.
- **Part B, 25 pages:** the unchanged dataset dictionary dated 29 August 2026. Its national
  scope, one-hour feature contract, table of contents and printed page numbers remain historical.

The distinction matters: schema validity does not prove measurement quality; clean measurements
can still leak future information; and passing those checks does not establish model accuracy
or permission to promote a release. Each gate links evidence to an allowed pipeline action.

## Rebuild

Run from the repository root with Python 3.12. Install document dependencies in a separate
environment so the active forecasting environment and its frozen dependency evidence stay intact:

```bash
uv venv --python 3.12 /tmp/powercast-dataset-docs
uv pip install --python /tmp/powercast-dataset-docs/bin/python -r docs/datasets/requirements-docs.txt
/tmp/powercast-dataset-docs/bin/python docs/datasets/build_dataset_documentation.py
```

Arial on macOS or DejaVu Sans on Linux is required. The builder uses the existing development
Parquet files and saved v2 quality reports; their exact paths are recorded in
[validation_snapshot.json](validation_snapshot.json). A checkout without those local artifacts
cannot refresh the snapshot. The checked-in guide and generated PDF remain readable.

The build reads source files, saved report files and development Parquet metadata only. It
verifies all 15 named test references and records source hashes and the observed schema.
It does not run experiments, fetch data or invoke the protected final-evaluation loader.
The snapshot records capture time and whether a freeze file exists; it is not a release decision.
Rebuilds refresh capture metadata and need not produce byte-identical PDFs.

The immutable source appendix is
[archive/project_dataset_documentation_2026-08-29.pdf](archive/project_dataset_documentation_2026-08-29.pdf).
Do not replace it with the merged output. The builder checks its 25 pages, then verifies
appended page content streams, extracted text, page dimensions and annotation counts before
atomically replacing the output PDF. The older scratch builder in `tmp/pdfs/` is not used.

## Verification

Run the existing focused checks in the project environment:

```bash
python -m pytest tests/models/test_release_v2.py tests/models/test_release_execution_v2.py tests/models/test_live_v2.py -q
python -m ruff check docs/datasets/build_dataset_documentation.py
python -m ruff format --check docs/datasets/build_dataset_documentation.py
```

The recorded run passed **35 tests**, with **449 deprecation warnings**. These tests exercise
controlled fixtures and temporary stores; they do not certify every raw dataset or prove
seven days of live availability. See [verification.json](verification.json) and the saved
[test output](evidence/focused_tests.log).

Render the rebuilt PDF with Poppler and inspect every page for overflow, clipping, orphaned
headings, readable tables and correct section transitions:

```bash
pdftoppm -scale-to 1100 -png output/pdf/project_dataset_documentation.pdf /tmp/powercast-dataset-page
```

## Teaching note

**What changed:** a current validation guide, source snapshot, reproducible builder and
verification record, linked from the project README.

**Why:** the earlier document was a useful dataset dictionary, but readers also need to know
which checks protect the current regional pipeline and what happens when a check fails.

**How verified:** focused v2 tests, builder lint/format checks, PDF rendering and archive
preservation checks. Enforced controls, diagnostics and proposed improvements are labelled
separately. No scientific or runtime implementation changes were required.

**Exercise:** explain why three valid quarter-hour rows cannot form a complete hourly target,
then trace the consequences through all four layers. A worked answer is in the guide.
