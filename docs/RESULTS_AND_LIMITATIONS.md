# Results and Limitations

## Measured research results

The detailed advanced results, paired run counts, confidence intervals and
saved output locations are in
[`ADVANCED_WIRELESS_RESEARCH_REPORT.md`](ADVANCED_WIRELESS_RESEARCH_REPORT.md).
Key measurements from those actual reports are summarized here:

- At normalized Doppler 0.10, reactive current CSI measured 25.0% PER and
  0.245 bits/channel-use; the existing plug-in predictor measured 44.4% PER
  and 0.171 goodput. This predictor did not improve reliability in that run.
- The uncoded 2x2 MIMO run measured pooled PER 98.9% for both ZF and MMSE;
  pooled BER was 19.2% for ZF and 16.1% for MMSE. **The evaluated uncoded
  2x2 spatial-multiplexing configuration measured 100% PER in the separate
  beamforming comparison report.** These large packet errors reflect the
  uncoded any-bit-error packet definition and do not establish coded MIMO
  performance.
- Pilot-estimated rank-one SVD beamforming measured 48.1% PER and 0.616
  bits/channel-use over its configured run; the paired SISO row measured
  88.1% PER and 0.170 goodput.
- Four-user max-rate scheduling measured 0.722 bits/channel-use. Round-robin
  guaranteed allocation in every user opportunity. Proportional fair had
  34.0% zero-allocation outage in the evaluated configuration and did not
  demonstrate higher aggregate fairness.

These comparisons are valid only within their stated backend and run
configuration. SISO, OFDM, mobility, MIMO, beamforming and OFDMA packet sizes,
channel models, pilot overhead, HARQ, coding and goodput denominators differ.
The unified application keeps their output tables separate.

## Limitations

- Synthetic research models are not hardware measurements, 3GPP conformance
  tests or production RAN behavior.
- The mobility tap process matches Jakes correlation at one lag but is a
  first-order Gauss-Markov model, not a full Jakes simulator.
- Experiment 35 calibration and control are empirical and distribution-bound;
  its static SISO OFDM training does not cover mobility, MIMO or multi-user
  links.
- MIMO and SVD modes use uncoded QPSK, no CRC/HARQ and simplified frequency
  domain channel estimation/detection.
- Multi-user OFDMA omits inter-cell interference, queues, traffic arrivals,
  coding, HARQ, MIMO, standardized control channels and NR scheduling details.
- Proportional-fair scheduling tracks a smoothed CSI-predicted service rate;
  its actual packet outcomes are measured independently. The tested setting
  showed a material zero-allocation outage rate.
- Confidence intervals are finite-simulation intervals, not distribution-free
  guarantees. Runtime is environment dependent.
- The dashboard and CLI are research tools, not a production 6G system.

No claim of 3GPP compliance, production readiness or NVIDIA endorsement is
made.
