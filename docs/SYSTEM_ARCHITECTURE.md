# System Architecture

The integrated package is under `src/sona/`.

- `constellations.py`: modulation mapping and hard-decision demapping.
- `channel.py`: flat-Rayleigh realization and complex AWGN.
- `channel_estimation.py`: pilot observation and Bayesian posterior.
- `feature_engineering.py`: exact nine-feature Experiment 25 schema.
- `model_loader.py`: artifact loading and structural validation.
- `ai_engine.py`: raw, calibrated, and clipped BER inference.
- `controller.py`: highest-rate-first reliability decision and strict outage.
- `transmitter.py` / `receiver.py`: payload and equalized demodulation.
- `simulator.py`: single-packet SISO simulation.
- `metrics.py`: transmitted-only BER/PER, outage, and goodput metrics.
- `system.py`: end-to-end policy orchestration.
- `ofdm/independent_validation.py`: reproducible multi-seed Experiment 31 policy simulation, paired fixed-modulation comparisons, per-packet traces, and Wilson confidence intervals.
- `ofdm/policy_sensitivity.py`: report loaders used by the Streamlit dashboard.
- `ofdm/model_diagnostics.py`: evaluates Experiment 35 PER probabilities against independent packet outcomes, performs seed-held-out calibration comparisons, and writes cluster-aware confidence intervals and plots.
- `ofdm/controller_benchmark.py`: fresh paired simulation benchmark of the existing, reliability-first, throughput-aware, risk-aware, and fixed-modulation policies with decision-level traces and cluster-bootstrap metrics.
- `ofdm/mobility.py`: seeded Doppler-correlated block Rayleigh channel, one-step Gauss-Markov/Jakes predictor, and channel prediction error metric.
- `ofdm/mobility_validation.py`: independent current-CSI, persistence, existing-predictor, no-information, and perfect-future-oracle comparisons with measured Experiment 31 outcomes.
- `sona/mimo/ofdm.py`: independent 1x1/2x2 frequency-selective OFDM link using orthogonal LS pilots and Sionna ZF/LMMSE equalizers.
- `sona/mimo/evaluation.py`: paired SISO and 2x2 ZF/MMSE Monte Carlo evaluation with BER, PER, pilot estimation error, goodput and detector runtime reports.
- `sona/mimo/beamforming.py`: rank-one per-subcarrier SVD precoding and receive combining from noisy LS pilot estimates.
- `sona/mimo/beamforming_evaluation.py`: fresh paired SISO, spatial-multiplexing and beamforming trials with seed-cluster confidence intervals.
- `sona/ofdm/multiuser.py`: shared-resource OFDMA link model and round-robin, max-rate, and proportional-fair subcarrier schedulers.
- `sona/ofdm/multiuser_evaluation.py`: paired fresh multi-user channel/pilot/payload/noise simulation, per-RB decisions, packet outcomes, fairness and goodput reports.
- `experiments/experiment42_mimo_ofdm_beamforming.py` and `experiment43_multiuser_ofdm_scheduling.py`: reproducible CLI entry points for those capabilities.
- `experiments/run_advanced_wireless_suite.py`: sequential orchestration for mobility, MIMO, beamforming and multi-user experiments, with a manifest that links the generated reports.

The independent OFDM validation runner creates channel, payload, pilot-noise,
and packet-noise draws from deterministic seed streams. It writes all traces
and aggregate CSV/JSON reports under `outputs/sona/`; it does not load the
existing evaluation dataset. The dashboard reads the generated adaptive and
fixed-baseline reports without modifying the SISO system path.

The MIMO and beamforming results use separate uncoded QPSK links and do not
reuse the SISO Experiment 35 predictor. Multi-user OFDMA generates every
candidate user's channel, pilot observation, payload and data noise once per
seed/SNR/slot, then applies each scheduler to that common slot. Resource
decisions and measured packet outcomes are retained separately in the output
tables. The dashboard reads reports from all three research links.

The AI engine receives only SNR, the pilot observation, the posterior estimate, posterior variance, and derived features. It never receives the true channel coefficient.
