
import os
import torch
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# EXPERIMENT 15: SIMPLIFIED 5G NR-STYLE OFDM SIMULATOR
# ============================================================

DEVICE = (
    f"cuda:{torch.cuda.current_device()}"
    if torch.cuda.is_available()
    else "cpu"
)

torch.manual_seed(42)

# -------------------- CONFIGURATION -------------------------

NUM_SUBCARRIERS = 64
NUM_OFDM_SYMBOLS = 14

CP_LENGTH = 16
NUM_CHANNEL_TAPS = 3

BATCH_SIZE = 2000

PILOT_SYMBOLS = [0, 7]
DATA_SYMBOLS = [
    i for i in range(NUM_OFDM_SYMBOLS)
    if i not in PILOT_SYMBOLS
]

SNR_DB_LIST = [0, 4, 8, 12, 16, 20, 24]

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 68)
print("EXPERIMENT 15: SIMPLIFIED 5G NR-STYLE OFDM")
print("=" * 68)

print("Device:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name())

print("Subcarriers:", NUM_SUBCARRIERS)
print("OFDM symbols per slot:", NUM_OFDM_SYMBOLS)
print("Cyclic prefix:", CP_LENGTH)
print("Channel taps:", NUM_CHANNEL_TAPS)
print("Pilot OFDM symbols:", PILOT_SYMBOLS)
print("Data OFDM symbols:", len(DATA_SYMBOLS))
print("Batch size:", BATCH_SIZE)

# -------------------- QPSK MODULATION -----------------------

def qpsk_modulate(bits):
    """
    Input:
        bits[..., 0] = real-axis bit
        bits[..., 1] = imaginary-axis bit

    Output:
        QPSK symbols with unit average power.
    """

    real = 1.0 - 2.0 * bits[..., 0].float()
    imag = 1.0 - 2.0 * bits[..., 1].float()

    return torch.complex(real, imag) / np.sqrt(2.0)


def qpsk_demodulate(symbols):
    """
    Hard-decision QPSK demodulation.
    """

    bit_real = (symbols.real < 0).long()
    bit_imag = (symbols.imag < 0).long()

    return torch.stack(
        [bit_real, bit_imag],
        dim=-1
    )


# -------------------- CHANNEL MODEL ------------------------

def generate_rayleigh_channel(batch_size, device):
    """
    Generate a 3-tap complex Rayleigh channel.

    Total average channel tap power is normalized to 1.
    Channel remains constant during one 14-symbol slot.
    """

    real = torch.randn(
        batch_size,
        NUM_CHANNEL_TAPS,
        device=device
    )

    imag = torch.randn(
        batch_size,
        NUM_CHANNEL_TAPS,
        device=device
    )

    taps = torch.complex(real, imag)

    taps = taps / np.sqrt(
        2.0 * NUM_CHANNEL_TAPS
    )

    return taps


def apply_time_domain_channel(tx, channel_taps):
    """
    Apply causal time-domain multipath convolution.

    tx shape: [batch, time_samples]
    taps shape: [batch, channel_taps]

    Output has the same length as tx.
    """

    rx = torch.zeros_like(tx)

    for tap_index in range(NUM_CHANNEL_TAPS):

        delay = tap_index

        if delay == 0:
            rx += (
                channel_taps[:, tap_index:tap_index + 1]
                * tx
            )
        else:
            rx[:, delay:] += (
                channel_taps[:, tap_index:tap_index + 1]
                * tx[:, :-delay]
            )

    return rx


# -------------------- TRANSMITTER --------------------------

def create_resource_grid(device):
    """
    Create a 14 x 64 OFDM resource grid.

    Two complete OFDM symbols are reserved for pilots.
    Remaining symbols carry QPSK data.
    """

    bits = torch.randint(
        0,
        2,
        (
            BATCH_SIZE,
            len(DATA_SYMBOLS),
            NUM_SUBCARRIERS,
            2
        ),
        device=device
    )

    data_symbols = qpsk_modulate(bits)

    resource_grid = torch.zeros(
        BATCH_SIZE,
        NUM_OFDM_SYMBOLS,
        NUM_SUBCARRIERS,
        dtype=torch.complex64,
        device=device
    )

    # Insert known pilot symbols.
    for pilot_index in PILOT_SYMBOLS:
        resource_grid[:, pilot_index, :] = 1.0 + 0.0j

    # Insert QPSK data symbols.
    for data_index, symbol_index in enumerate(DATA_SYMBOLS):
        resource_grid[:, symbol_index, :] = (
            data_symbols[:, data_index, :]
        )

    return resource_grid, bits


# -------------------- OFDM MODULATION ----------------------

def ofdm_modulate(resource_grid):
    """
    Convert frequency-domain resource grid into
    time-domain OFDM symbols and add cyclic prefix.
    """

    time_domain = torch.fft.ifft(
        resource_grid,
        dim=-1,
        norm="ortho"
    )

    cyclic_prefix = time_domain[:, :, -CP_LENGTH:]

    tx_with_cp = torch.cat(
        [cyclic_prefix, time_domain],
        dim=-1
    )

    return tx_with_cp


# -------------------- OFDM DEMODULATION --------------------

def ofdm_demodulate(rx_with_cp):
    """
    Remove cyclic prefix and perform FFT.
    """

    useful_samples = rx_with_cp[
    ...,
    CP_LENGTH:CP_LENGTH + NUM_SUBCARRIERS
    ]

    return torch.fft.fft(
        useful_samples,
        dim=-1,
        norm="ortho"
    )


# -------------------- MAIN SIMULATION ----------------------

def run_experiment():

    results = {
        "snr": [],
        "perfect_ber": [],
        "estimated_ber": [],
        "channel_nmse": []
    }

    # Generate the same transmitted data and channel
    # for every SNR point to make comparisons consistent.

    resource_grid, transmitted_bits = create_resource_grid(DEVICE)

    channel_taps = generate_rayleigh_channel(
        BATCH_SIZE,
        DEVICE
    )

    # Frequency response of each channel.
    true_channel = torch.fft.fft(
        channel_taps,
        n=NUM_SUBCARRIERS,
        dim=-1
    )

    # OFDM modulation and cyclic-prefix insertion.
    tx_with_cp = ofdm_modulate(resource_grid)

    # Combine all OFDM symbols for channel processing.
    batch, symbols, samples = tx_with_cp.shape

    tx_flat = tx_with_cp.reshape(
        batch * symbols,
        samples
    )

    # Each slot's channel is repeated for its 14 symbols.
    channel_repeated = channel_taps.repeat_interleave(
        NUM_OFDM_SYMBOLS,
        dim=0
    )

    print("\nStarting SNR simulation...\n")

    for snr_db in SNR_DB_LIST:

        snr_linear = 10.0 ** (snr_db / 10.0)

        noise_variance = 1.0 / snr_linear

        # Apply time-domain multipath channel.
        rx_flat = apply_time_domain_channel(
            tx_flat,
            channel_repeated
        )

        # Add complex AWGN.
        noise_real = torch.randn_like(rx_flat.real)
        noise_imag = torch.randn_like(rx_flat.imag)

        noise = torch.complex(
            noise_real,
            noise_imag
        ) * np.sqrt(noise_variance / 2.0)

        rx_flat = rx_flat + noise

        # Restore [batch, OFDM symbols, samples].
        rx_with_cp = rx_flat.reshape(
            batch,
            symbols,
            samples
        )

        # Remove CP and perform FFT.
        received_grid = ofdm_demodulate(
            rx_with_cp
        )

        # ---------------- CHANNEL ESTIMATION ----------------

        # LS estimate using both known pilot symbols.
        pilot_estimates = []

        for pilot_index in PILOT_SYMBOLS:

            known_pilot = resource_grid[
                :,
                pilot_index,
                :
            ]

            received_pilot = received_grid[
                :,
                pilot_index,
                :
            ]

            ls_estimate = received_pilot / known_pilot

            pilot_estimates.append(ls_estimate)

        estimated_channel = torch.stack(
            pilot_estimates,
            dim=0
        ).mean(dim=0)

        # ---------------- DATA EXTRACTION -------------------

        received_data = received_grid[
            :,
            DATA_SYMBOLS,
            :
        ]

        # Expand channel estimates for all data symbols.
        estimated_channel_expanded = (
            estimated_channel.unsqueeze(1)
        )

        true_channel_expanded = (
            true_channel.unsqueeze(1)
        )

        # ---------------- MMSE EQUALIZATION -----------------

        estimated_equalized = (
            estimated_channel_expanded.conj()
            * received_data
        ) / (
            estimated_channel_expanded.abs().square()
            + noise_variance
        )

        perfect_equalized = (
            true_channel_expanded.conj()
            * received_data
        ) / (
            true_channel_expanded.abs().square()
            + noise_variance
        )

        # ---------------- DEMODULATION ----------------------

        estimated_bits = qpsk_demodulate(
            estimated_equalized
        )

        perfect_bits = qpsk_demodulate(
            perfect_equalized
        )

        # ---------------- BER CALCULATION -------------------

        estimated_errors = (
            estimated_bits != transmitted_bits
        ).sum().item()

        perfect_errors = (
            perfect_bits != transmitted_bits
        ).sum().item()

        total_bits = transmitted_bits.numel()

        estimated_ber = estimated_errors / total_bits
        perfect_ber = perfect_errors / total_bits

        # ---------------- CHANNEL NMSE ----------------------

        nmse = (
            (estimated_channel - true_channel).abs().square().sum()
            /
            true_channel.abs().square().sum()
        ).item()

        results["snr"].append(snr_db)
        results["estimated_ber"].append(estimated_ber)
        results["perfect_ber"].append(perfect_ber)
        results["channel_nmse"].append(nmse)

        print(
            f"SNR {snr_db:2d} dB | "
            f"Perfect CSI BER: {perfect_ber:.6e} | "
            f"Estimated CSI BER: {estimated_ber:.6e} | "
            f"Channel NMSE: {nmse:.6e}"
        )

    return results, resource_grid


# -------------------- VISUALIZATION -----------------------

def save_resource_grid():

    grid = np.zeros(
        (NUM_OFDM_SYMBOLS, NUM_SUBCARRIERS)
    )

    for pilot_index in PILOT_SYMBOLS:
        grid[pilot_index, :] = 1

    for data_index in DATA_SYMBOLS:
        grid[data_index, :] = 2

    plt.figure(figsize=(12, 5))

    plt.imshow(
        grid,
        aspect="auto",
        interpolation="nearest"
    )

    plt.title("Simplified 5G NR-Style OFDM Resource Grid")
    plt.xlabel("Subcarrier Index")
    plt.ylabel("OFDM Symbol Index")

    plt.yticks(range(NUM_OFDM_SYMBOLS))

    colorbar = plt.colorbar()
    colorbar.set_ticks([0, 1, 2])
    colorbar.set_ticklabels(["Unused", "Pilot", "Data"])

    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/5g_nr_resource_grid.png",
        dpi=200
    )

    plt.close()


def save_ber_graph(results):

    snr = np.array(results["snr"])

    perfect = np.array(results["perfect_ber"])
    estimated = np.array(results["estimated_ber"])

    # A tiny display floor makes zero-error points visible.
    # It does not change the actual BER values.
    display_floor = 1.0 / (
        BATCH_SIZE
        * len(DATA_SYMBOLS)
        * NUM_SUBCARRIERS
        * 2
    )

    plt.figure(figsize=(10, 6))

    plt.semilogy(
        snr,
        np.maximum(perfect, display_floor),
        marker="o",
        label="Perfect CSI"
    )

    plt.semilogy(
        snr,
        np.maximum(estimated, display_floor),
        marker="s",
        label="Pilot-based LS channel estimation"
    )

    plt.xlabel("SNR (dB)")
    plt.ylabel("Bit Error Rate")
    plt.title("5G NR-Style OFDM: BER Performance")
    plt.grid(True, which="both")
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/5g_nr_ofdm_ber.png",
        dpi=200
    )

    plt.close()


def save_nmse_graph(results):

    plt.figure(figsize=(9, 5))

    plt.semilogy(
        results["snr"],
        results["channel_nmse"],
        marker="o"
    )

    plt.xlabel("SNR (dB)")
    plt.ylabel("Channel Estimation NMSE")
    plt.title("Pilot-Based Channel Estimation Accuracy")
    plt.grid(True, which="both")

    plt.tight_layout()

    plt.savefig(
        f"{OUTPUT_DIR}/5g_nr_channel_nmse.png",
        dpi=200
    )

    plt.close()


# -------------------- EXECUTION ----------------------------

if __name__ == "__main__":

    results, resource_grid = run_experiment()

    save_resource_grid()
    save_ber_graph(results)
    save_nmse_graph(results)

    print("\n" + "=" * 68)
    print("EXPERIMENT 15 COMPLETED")
    print("=" * 68)

    print("\nGenerated graphs:")
    print("1. outputs/5g_nr_resource_grid.png")
    print("2. outputs/5g_nr_ofdm_ber.png")
    print("3. outputs/5g_nr_channel_nmse.png")

    print("\nFinal summary at each SNR:")

    for i, snr in enumerate(results["snr"]):

        print(
            f"{snr:2d} dB | "
            f"Perfect BER: {results['perfect_ber'][i]:.6e} | "
            f"Estimated BER: {results['estimated_ber'][i]:.6e}"
        )

    print("\nEXPERIMENT SUCCESSFULLY FINISHED")
