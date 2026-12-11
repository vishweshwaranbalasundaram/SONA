# SONA Final Release Checklist

Release validation performed on 2026-12-11 from the repository root with the
project `.venv`.

## Supported workflows

- [x] SISO baseline configuration loads, runs, saves packet CSV and summary,
  and fingerprints the Experiment 25 artifact.
- [x] OFDM AI-control configuration loads Experiment 35, runs through
  Experiment 31, records predictions, controller decisions, actual packet
  outcomes and HARQ attempts, and fingerprints both protected inputs.
- [x] Mobility mode runs the independent mobility validation and saves its
  mode-specific report tables.
- [x] MIMO and beamforming mode runs both adapters and keeps their reports
  separate.
- [x] Multi-user OFDMA mode writes subcarrier decisions and user packet
  outcomes for round-robin, max-rate and proportional-fair scheduling.
- [x] All mode examples in `configs/` parse and validate.
- [x] Invalid configuration and missing-model-artifact behavior have tests.
- [x] Each run writes a unique `configuration.json` and `run_manifest.json`
  with mode, configuration, seeds, assumptions, artifacts, measured outcomes
  and output paths.

## Integration and reliability

- [x] Mode adapters call the existing backends and do not merge their PHY
  results into cross-mode metrics.
- [x] Repeated SISO and OFDM runs produce reproducible measured summaries.
- [x] Experiment 31 source and Experiment 25/35 model artifacts are
  fingerprinted before/after protected runs; tests confirm no mutation.
- [x] The dashboard reuses its cached Experiment 25 bundle and closes rendered
  figures after display.
- [x] Missing reports are handled section-by-section; a missing Experiment 25
  artifact disables SISO panels without blocking other modes.
- [x] The full advanced suite completed a fresh smoke run for mobility, MIMO,
  beamforming and multi-user OFDMA under
  `outputs/sona/release_smoke_final_rerun/`.
- [x] The advanced-suite runner writes to an isolated output tree by default
  and does not overwrite standalone research reports.
- [x] Dashboard AppTest loaded the mode launcher and research sections, then
  launched a real SISO mode run with no exceptions.
- [x] A live Streamlit server returned HTTP 200 at both the app route and
  `/_stcore/health`.

## Installation and commands

- [x] Editable package install succeeded using the documented `uv` workflow;
  the environment's pinned dependencies were already installed.
- [x] `sona --help` and `run.py --help` list the `dashboard` and `run`
  commands.
- [x] A configured SISO CLI run produced a complete run manifest and measured
  20-packet report.
- [x] The documented application launch command is
  `.\.venv\Scripts\python.exe run.py` from PowerShell at the repository root.
- [x] The documented complete suite command is
  `.\.venv\Scripts\python.exe -m pytest -q`.

## Reports and research claims

- [x] Standalone mobility, MIMO, beamforming and multi-user reports remain at
  their original output paths; new orchestrated runs are isolated.
- [x] `ADVANCED_WIRELESS_RESEARCH_REPORT.md` values match the generated CSV
  summaries and record the 100% PER result for uncoded 2x2 multiplexing in the
  beamforming comparison configuration.
- [x] Backend-specific limitations and metric denominators are documented.
- [x] No 3GPP compliance, production 6G readiness or hardware performance is
  claimed.
- [x] Dashboard charts and tables load generated simulator reports; no dummy
  values are substituted for unavailable metrics.

## Final integration test result (2026-12-11)

```text
78 passed in 139.69s

## Full suite retest during GitHub preparation (2026-12-12)

The documented command was rerun after release documentation and public
artifact preparation:

```text
78 passed in 77.95s
```
```

Run the complete check with:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Remaining work is optional research improvement: coded/HARQ MIMO, temporal
prediction trained for mobility, queue-aware fairness constraints, additional
seeds for narrower confidence intervals, interference and hardware-radio
validation. These are limitations/future experiments, not release blockers
for the implemented research prototype.
