# Usage

## Launch the application

The simplest command launches the Streamlit dashboard:

```powershell
.\.venv\Scripts\python.exe run.py
```

Equivalent commands are `python run.py dashboard` and
`.\.venv\Scripts\sona.exe dashboard`. The sidebar mode launcher can execute
all supported modes with a seed and the relevant packet, channel, user and PER
controls. Each launch writes a unique run folder and shows the resulting
manifest and measured summary.

## Run a configured mode

```powershell
.\.venv\Scripts\sona.exe run --config configs\siso_baseline.json
.\.venv\Scripts\sona.exe run --config configs\ofdm_ai_control.json
.\.venv\Scripts\sona.exe run --config configs\mobility_validation.json
.\.venv\Scripts\sona.exe run --config configs\mimo_beamforming.json
.\.venv\Scripts\sona.exe run --config configs\multiuser_ofdma.json
```

The root `run.py` wrapper accepts the same commands. `--mode` overrides the
mode in a configuration, `--seed` overrides its primary seed, and
`--output-root` selects a base directory. Configuration fields are validated;
unknown fields, unsupported policies, invalid dimensions and missing model
artifacts fail before a run is marked complete.

Modes are `siso`, `ofdm`, `mobility`, `mimo_beamforming`, and
`multiuser_ofdma`. The MIMO mode produces distinct spatial-multiplexing and
beamforming reports. Unsupported PHY metrics remain absent or are labeled in
the dashboard; they are never filled with dummy values.

## Run advanced independent studies

```powershell
.\.venv\Scripts\python.exe experiments\run_advanced_wireless_suite.py `
  --stages mobility mimo beamforming multiuser `
  --seeds 7601 7602 7603 --snrs 0 4 8 12 16 20 `
  --channels 20 --mobility-channels 4 --mobility-steps 6 `
  --multiuser-slots 40 --users 4 --bootstrap-replicates 300
```

The suite writes to `outputs/sona/advanced_suite/` by default and preserves
the standalone reports. Its manifest lists only the stages run. The dashboard
uses stages in the suite manifest when present and otherwise falls back to
the standalone reports.

The individual controller, reliability diagnostics, mobility, MIMO,
beamforming and multi-user experiment commands are documented in
[`README.md`](../README.md).

## Outputs

- One-shot mode runs: `outputs/sona/runs/<mode>_<UTC timestamp>_seed<seed>_<id>/`
- Advanced suite: `outputs/sona/advanced_suite/`
- Standalone research reports: `outputs/sona/{mobility,mimo_2x2,beamforming,multiuser_ofdm}/`
- Existing controller/reliability reports: their original `outputs/sona/`
  paths.

Each run folder contains `configuration.json` and `run_manifest.json`; the
manifest gives the exact locations of CSV/JSON tables, plots and nested reports.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```
