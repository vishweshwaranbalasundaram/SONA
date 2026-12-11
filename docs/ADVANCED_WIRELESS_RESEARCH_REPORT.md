# SONA Advanced Wireless Research Report

## Scope

This report records the mobility, MIMO, beamforming and multi-user OFDMA
simulations generated for the SONA research prototype. These are separate
reproducible research links connected to the shared dashboard; they do not
replace the accepted SISO implementation, Experiment 31 or Experiment 35.
Results below come from the saved CSV/JSON reports in `outputs/sona/` and were
not generated from cached evaluation rows.

## Mobility prediction

The independent run used seeds 7601–7603, four channel paths per seed, six
time steps, normalized Doppler values `0`, `0.01`, `0.05`, and `0.10`, and SNR
values 0, 8, and 16 dB. The one-step channel correlation tracked the configured
Jakes value; the implemented channel is first-order Gauss-Markov and its
multi-step autocorrelation is not a full Jakes process.

At normalized Doppler `0.10`, the reactive current-CSI policy had measured PER
25.0% and goodput 0.245 bits/channel-use. The previous noisy-LS plug-in
predictor had PER 44.4% and goodput 0.171; persistence had PER 44.8% and
goodput 0.170. The non-deployable perfect-future oracle measured PER 21.9% and
goodput 0.268. At normalized Doppler `0.05`, the plug-in predictor also had
higher PER than current CSI (34.0% versus 19.6%). The results do not support a
claim that the current predictor improves packet reliability; they identify a
need for a trained temporal predictor and better validation across seeds.
The no-information baseline selected outage for every opportunity under the
configured 10% PER target.

Sanitized aggregate CSV tables are included in
[`outputs/sona/public_release/`](../outputs/sona/public_release/), including
mobility summaries by mode/Doppler, SNR, and seed. Detailed channel and
prediction traces remain in the local research output tree.

## 2x2 MIMO-OFDM

The paired study used three seeds, 20 channels per seed, six SNR points from 0
to 20 dB, 64 subcarriers, four data symbols, LS pilots and uncoded QPSK. Each
method had 360 packet trials. Pooled over SNR, the measured results were:

| Method | BER | PER (95% cluster CI) | Goodput (bits/channel-use) |
| --- | ---: | ---: | ---: |
| SISO MMSE | 0.1216 | 0.8944 (0.8528–0.9333) | 0.1608 |
| 2x2 ZF | 0.1919 | 0.9889 (0.9750–0.9972) | 0.0296 |
| 2x2 MMSE | 0.1606 | 0.9889 (0.9750–0.9972) | 0.0296 |

The two-stream methods carry twice the uncoded payload bits per packet, so an
any-bit-error packet rule strongly penalizes their PER. Their measured BER
falls with SNR and MMSE outperforms ZF, but this run does not establish a
reliable coded MIMO link. Coding, CRC and HARQ are not present in this MIMO
subsystem.

Sanitized summary, per-SNR, and per-seed tables are included in
[`outputs/sona/public_release/`](../outputs/sona/public_release/). The full
packet-level report remains in the local research output tree.

## Pilot-estimated SVD beamforming

The independent paired run used seeds 8801–8803, 20 channel realizations per
seed, 0–20 dB SNR, 64 subcarriers and four data symbols. The rank-one SVD
precoder and combiner were calculated from noisy LS pilot estimates. Each
method had 360 packet trials.

| Method | BER | PER (95% cluster CI) | Goodput (95% cluster CI, bits/channel-use) |
| --- | ---: | ---: | ---: |
| SISO MMSE | 0.1259 | 0.8806 (0.8402–0.9167) | 0.1699 (0.1185–0.2273) |
| 2x2 ZF | 0.1979 | 1.0000 (1.0000–1.0000) | 0.0000 (0.0000–0.0000) |
| 2x2 MMSE | 0.1658 | 1.0000 (1.0000–1.0000) | 0.0000 (0.0000–0.0000) |
| Rank-one SVD beamforming | 0.0373 | 0.4806 (0.4556–0.5056) | 0.6156 (0.5860–0.6453) |

In this uncoded, packet-level simulation, rank-one beamforming substantially
outperformed the SISO and two-stream modes because it combines spatial gain
while carrying one stream. This result is specific to the channel, SNR,
payload and any-bit-error packet definition above; it is not a standards-level
MIMO result or a guarantee for coded links.

Sanitized summary, per-SNR, and per-seed tables plus selected figures are in
[`outputs/sona/public_release/`](../outputs/sona/public_release/). Detailed
packet traces remain in the local research output tree.

## Multi-user OFDMA scheduling

The paired run used seeds 9101–9103, 40 slots per seed and SNR, four users, 64
subcarriers, one pilot symbol and four QPSK data symbols. Every policy received
the same user-specific channels, pilot noise, payload bits and data noise for
each slot. Each user had 2,880 packet opportunities across the full run.

| Scheduler | PER among transmissions (95% cluster CI) | Availability | Outage | Goodput (95% cluster CI, bits/channel-use) | Jain throughput index |
| --- | ---: | ---: | ---: | ---: | ---: |
| Round-robin | 0.8122 (0.8010–0.8292) | 1.0000 | 0.0000 | 0.2672 (0.2430–0.2830) | 0.9990 |
| Max-rate | 0.4976 (0.4876–0.5109) | 0.9552 | 0.0448 | 0.7220 (0.7070–0.7361) | 0.9980 |
| Proportional fair | 0.7712 (0.7686–0.7743) | 0.6601 | 0.3399 | 0.2736 (0.2490–0.2901) | 0.9914 |

Max-rate produced the highest measured goodput by assigning resources to
favorable channels, while round-robin guaranteed each user a resource in every
slot. In this configuration, the proportional-fair policy had a substantial
zero-allocation outage rate and did not improve aggregate Jain fairness over
the other methods. Its smoothed state tracks pilot-CSI predicted service; the
packet outcomes and goodput remain measured from simulated decoding. These
results motivate additional scheduler work, particularly service guarantees
for users receiving no subcarriers and evaluation with coding, queue state and
traffic arrivals.

Sanitized aggregate summary, per-SNR, and per-seed tables plus a scheduler
comparison figure are in
[`outputs/sona/public_release/`](../outputs/sona/public_release/). Full
per-subcarrier decisions, candidate CSI/utilities, and packet traces remain in
the local research output tree.

## Reproduction and dashboard

Each study can be run independently with its numbered experiment script, or
the studies can be orchestrated with:

```powershell
.\.venv\Scripts\python.exe experiments\run_advanced_wireless_suite.py `
  --stages mobility mimo beamforming multiuser `
  --seeds 7601 7602 7603 --snrs 0 4 8 12 16 20
```

The suite writes an `advanced_wireless_suite_manifest.json` under
`outputs/sona/advanced_suite/`, preserving the standalone research reports.
The Streamlit dashboard loads suite reports when present and otherwise falls
back to the standalone reports; it provides scheduler and decision-trace
controls. All dashboard plots use generated simulation outputs. The final
automated suite passed 78 tests during release validation;
the dashboard smoke test loaded the generated reports without Streamlit
exceptions.

## Research status

The project now has reproducible SISO reliability control, OFDM policy
validation, Doppler-correlated mobility experiments, 2x2 spatial multiplexing,
pilot-estimated rank-one beamforming, and multi-user OFDMA scheduling. These
are research prototype capabilities. Standard-compliant NR PHY/MAC, coded
MIMO-HARQ, learned mobility prediction, inter-cell interference, multi-cell
RAN control and hardware-radio validation remain future work.
