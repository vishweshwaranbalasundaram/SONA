# SONA Architecture

SONA uses one application entry point and keeps distinct physical-layer
backends behind mode adapters. Shared run configuration and reporting do not
imply that different links have the same channel, packet, reliability or
goodput definitions.

```mermaid
flowchart LR
  User[CLI or Streamlit] --> Config[SONARunConfig and JSON]
  Config --> Router[sona.orchestration.run_sona]
  Router --> SISO[SISO Experiment 25]
  Router --> OFDM[OFDM Experiment 31 plus Experiment 35]
  Router --> MOB[Mobility validation]
  Router --> MIMO[MIMO ZF/MMSE plus SVD beamforming]
  Router --> MU[Multi-user OFDMA]
  SISO --> R[Mode-specific results and run manifest]
  OFDM --> R
  MOB --> R
  MIMO --> R
  MU --> R
  R --> Dashboard[Streamlit report views]
```

## Application entry points

- `run.py` launches the dashboard with no arguments and delegates CLI commands
  to `sona.cli`.
- `sona dashboard` starts Streamlit.
- `sona run --config configs/<mode>.json` runs one configured simulation.
- `experiments/run_advanced_wireless_suite.py` runs the reproducible multi-seed
  mobility, MIMO, beamforming and multi-user studies and writes a manifest.

## Mode adapters

| Mode | Backend | AI/control | Output scope |
| --- | --- | --- | --- |
| `siso` | Flat block-Rayleigh/AWGN, `WirelessIntelligenceSystem` | Experiment 25 BER model and SISO reliability controller; optionally fixed modulation | Packet decisions and SISO summary |
| `ofdm` | Experiment 31 frequency-selective packet simulator | Experiment 35 PER model and configurable OFDM RAN policy; HARQ runs in Experiment 31 | Per-packet feature, prediction, decision, actual feedback and HARQ trace |
| `mobility` | Mobility extension over Experiment 31 | Experiment 35 control evaluated against reactive, predictor and oracle references | Separate mobility tables and channel prediction statistics |
| `mimo_beamforming` | Sionna 2.2.1 MIMO-OFDM research link | SISO, 2x2 ZF/MMSE and pilot-estimated rank-one SVD beamforming | Independent MIMO and beamforming subreports in separate directories |
| `multiuser_ofdma` | One-transmit-antenna per-user OFDMA link | Round-robin, max-rate and proportional-fair scheduling | Resource decisions, user packet outcomes and scheduler metrics |

`SONARunConfig` validates and records common plus mode-specific fields. A
configuration can be loaded from JSON, passed directly to `run_sona`, used by
the CLI, or constructed by the dashboard launcher. The runner validates
required artifacts before creating a run folder, fingerprints protected
Experiment 31/model files before and after execution, and writes each run to a
unique directory under `outputs/sona/runs/` by default.

Every `run_manifest.json` records the mode, configuration, actual seeds, SNRs,
channel assumptions, model artifact path and SHA-256 when used, controller or
scheduler, measured outcomes and exact output paths. MIMO and SVD summaries
remain separate. The dashboard loads those per-mode schemas independently; it
does not pool results from different PHYs into one comparison.

## Model and PHY boundaries

The Experiment 25 model predicts BER for the original SISO mode. Experiment
35 predicts post-HARQ packet error for the Experiment 31 SISO OFDM backend.
Neither model is presented as valid for MIMO, beamforming or multi-user OFDMA.
Those modules report simulator-derived measurements and do not fabricate AI
predictions.

For the detailed module inventory and equations, see
[`SYSTEM_ARCHITECTURE.md`](SYSTEM_ARCHITECTURE.md) and
[`MATHEMATICAL_MODEL.md`](MATHEMATICAL_MODEL.md).
