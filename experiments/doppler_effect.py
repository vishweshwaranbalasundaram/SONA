
import math
from pathlib import Path

import matplotlib.pyplot as plt
import torch


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

DEVICE = torch.device(
    f"cuda:{torch.cuda.current_device()}"
    if torch.cuda.is_available()
    else "cpu"
)

CARRIER_FREQUENCY = 3.5e9  # 3.5 GHz
SPEEDS_KMH = [0, 30, 60, 120]

SPEED_OF_LIGHT = 3e8

SAMPLE_RATE = 2000
DURATION = 0.5
NUM_SAMPLES = int(SAMPLE_RATE * DURATION)

NUM_PATHS = 64
MAX_LAG = 250

torch.manual_seed(42)

print("=" * 65)
print("EXPERIMENT 12: MOBILITY AND DOPPLER EFFECT")
print("=" * 65)
print(f"Device: {DEVICE}")
if DEVICE.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(DEVICE)}")

print(f"Carrier frequency: {CARRIER_FREQUENCY / 1e9:.2f} GHz")
print(f"Sample rate: {SAMPLE_RATE} Hz")
print(f"Simulation duration: {DURATION} seconds")
print(f"Multipath components: {NUM_PATHS}")


# --------------------------------------------------
# 2. TIME AND MULTIPATH PARAMETERS
# --------------------------------------------------

time = torch.arange(
    NUM_SAMPLES, device=DEVICE, dtype=torch.float32
) / SAMPLE_RATE

# Random arrival angles and initial phases.
# The same paths are reused for every speed.
angles = 2 * math.pi * torch.rand(NUM_PATHS, device=DEVICE)
phases = 2 * math.pi * torch.rand(NUM_PATHS, device=DEVICE)

# Doppler projection for each path.
# Each path has a different Doppler frequency.
angle_projection = torch.cos(angles)

channel_results = {}
correlation_results = {}
doppler_results = {}


# --------------------------------------------------
# 3. GENERATE THE TIME-VARYING CHANNEL
# --------------------------------------------------

for speed_kmh in SPEEDS_KMH:

    speed_mps = speed_kmh / 3.6

    max_doppler = (
        speed_mps / SPEED_OF_LIGHT
    ) * CARRIER_FREQUENCY

    doppler_results[speed_kmh] = max_doppler

    # Individual multipath Doppler frequencies.
    path_dopplers = max_doppler * angle_projection

    # Channel matrix: [paths, time samples].
    phase_matrix = (
        2 * math.pi * path_dopplers[:, None] * time[None, :]
        + phases[:, None]
    )

    paths = torch.exp(1j * phase_matrix)

    # Sum all paths and normalize average channel power.
    h = torch.sum(paths, dim=0) / math.sqrt(NUM_PATHS)

    # Store the channel.
    channel_results[speed_kmh] = h

    # --------------------------------------------------
    # 4. ESTIMATE TEMPORAL AUTOCORRELATION
    # --------------------------------------------------

    channel_power = torch.mean(torch.abs(h) ** 2)

    correlations = []

    for lag in range(MAX_LAG + 1):
        if lag == 0:
            correlation = torch.tensor(
                1.0, device=DEVICE
            )
        else:
            numerator = torch.mean(
                h[lag:] * torch.conj(h[:-lag])
            )

            correlation = (
                torch.abs(numerator) / channel_power
            )

        correlations.append(correlation.real)

    correlation_results[speed_kmh] = torch.stack(
        correlations
    ).detach().cpu().numpy()

    print(
        f"Speed: {speed_kmh:3d} km/h | "
        f"Maximum Doppler: {max_doppler:8.2f} Hz | "
        f"Average channel power: {channel_power.item():.4f}"
    )


# --------------------------------------------------
# 5. PLOT CHANNEL MAGNITUDE
# --------------------------------------------------

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

time_cpu = time.detach().cpu().numpy()

plt.figure(figsize=(11, 6))

for speed in SPEEDS_KMH:
    h = channel_results[speed].detach().cpu().numpy()

    plt.plot(
        time_cpu,
        torch.abs(channel_results[speed]).cpu().numpy(),
        label=f"{speed} km/h"
    )

plt.xlabel("Time (seconds)")
plt.ylabel("Channel magnitude |h(t)|")
plt.title("Channel Variation at Different Mobile Speeds")
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig(output_dir / "doppler_channel_magnitude.png", dpi=200)
plt.close()


# --------------------------------------------------
# 6. PLOT CHANNEL AUTOCORRELATION
# --------------------------------------------------

lags = torch.arange(
    MAX_LAG + 1, device=DEVICE
).cpu().numpy() / SAMPLE_RATE

plt.figure(figsize=(11, 6))

for speed in SPEEDS_KMH:
    plt.plot(
        lags,
        correlation_results[speed],
        label=f"{speed} km/h"
    )

plt.xlabel("Time lag (seconds)")
plt.ylabel("Normalized correlation magnitude")
plt.title("Channel Correlation vs Time Lag")
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig(output_dir / "doppler_channel_correlation.png", dpi=200)
plt.close()


# --------------------------------------------------
# 7. PRINT DOPPLER SUMMARY
# --------------------------------------------------

print("\nDOPPLER SUMMARY")
print("-" * 50)

for speed in SPEEDS_KMH:
    print(
        f"{speed:3d} km/h -> "
        f"{doppler_results[speed]:.2f} Hz"
    )

print("\nEXPERIMENT COMPLETED")
print(f"Graphs saved in: {output_dir.resolve()}")
print("=" * 65)
