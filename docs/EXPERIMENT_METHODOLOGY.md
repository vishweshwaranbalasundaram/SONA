# Experiment Methodology

## Reproducibility

All public run configurations specify a primary seed. Multi-seed mode
configurations list their seed trajectories explicitly; otherwise the runner
derives three consecutive nonnegative seeds for multi-seed modes. Backends
derive their channel, payload, pilot-noise and data-noise streams from those
seeds. A repeated configuration reproduces packet/decision metrics while each
execution receives a unique output directory and run ID.

Each manifest records its configuration, seed(s), SNR points, model artifact
fingerprints, controller/scheduler, channel assumptions and report paths.
Experiment 31 source and model bundles used by SISO/OFDM modes are fingerprinted
before and after the run. The runner fails if a protected input changes.

## Pairing and independence

- OFDM policy validation and controller comparisons use newly generated
  channel/payload conditions with fixed per-modulation outcomes where those
  outcomes are paired.
- Mobility controller variants share actual channel paths, payloads and stored
  per-modulation outcomes for the same target packet and SNR. Oracle modes are
  explicitly labeled non-deployable.
- MIMO, SISO and beamforming evaluations share generated channel and payload
  conditions. Their packet sizes, spatial streams and pilot overhead differ;
  goodput is normalized to resource time and results remain separate.
- Multi-user schedulers use the same per-user channel taps, pilot noise,
  payload and data noise for every policy in a seed/SNR/slot.
- SISO baseline packet runs are independent of OFDM, MIMO and multi-user
  outputs. No cross-PHY aggregate is computed.

## Metrics and denominators

Definitions are backend-specific and retained in each JSON report.

- **SISO:** BER counts decoded bit errors over transmitted data bits; PER counts
  failed transmitted packets; outage is separate; goodput fraction divides
  correctly received payload bits by scheduled payload opportunities.
- **Experiment 31 OFDM:** PER is measured after the backend's CRC/Hamming and
  up-to-three-attempt Chase HARQ process. Actual HARQ attempts and channel uses
  are recorded. Experiment 35 predicts the corresponding post-HARQ PER and is
  not multiplied by a second reliability estimate.
- **Mobility:** includes Experiment 31 PER/HARQ outcomes and separate channel
  prediction MSE/NMSE. Bootstrap clusters preserve a seed/channel trajectory.
- **MIMO and beamforming:** uncoded packet failure means any payload bit is
  wrong. Goodput counts successful payload bits over pilot/data OFDM time
  samples, including cyclic prefix. The 2x2 multiplexing mode sends two streams;
  SISO and rank-one beamforming send one.
- **Multi-user OFDMA:** PER is among user packets with at least one allocated
  subcarrier. Zero allocation is an outage opportunity. Cell goodput counts
  successful payload bits over each cell slot's time-frequency resources once;
  Jain's index is computed from per-user delivered-bit totals.

## Confidence intervals

SISO/OFDM reports use the interval methods named by those experiments.
Mobility, MIMO, beamforming and multi-user summaries use percentile bootstrap
intervals over channel or independent seed clusters. These intervals describe
the configured simulator and finite sample. Small seed counts produce
uncertain estimates; they do not provide formal reliability guarantees.

## Data leakage and model scope

No independent validation mode loads the old 180-row evaluation dataset as new
validation. AI predictors receive observed/estimated features according to
their backend and do not receive true future CSI outside the labeled oracle.
Experiment 25 is used only by its validated SISO mode. Experiment 35 is used
only for SISO OFDM/Experiment 31 and the stated mobility analysis. Neither is
claimed valid for MIMO, beamforming or multi-user OFDMA.
