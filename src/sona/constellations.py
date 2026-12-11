import numpy as np

POINTS = {}
LABELS = {}

_bpsk_points = np.array([1+0j, -1+0j], dtype=np.complex128)
_bpsk_labels = np.array([[0], [1]], dtype=np.int64)
POINTS["BPSK"], LABELS["BPSK"] = _bpsk_points, _bpsk_labels

_qpsk_points = np.array([
    (1+1j)/np.sqrt(2), (1-1j)/np.sqrt(2),
    (-1+1j)/np.sqrt(2), (-1-1j)/np.sqrt(2),
], dtype=np.complex128)
_qpsk_labels = np.array([[0,0],[0,1],[1,0],[1,1]], dtype=np.int64)
POINTS["QPSK"], LABELS["QPSK"] = _qpsk_points, _qpsk_labels

qam_levels = {(0,0):-3,(0,1):-1,(1,1):1,(1,0):3}
_qam_points, _qam_labels = [], []
for index in range(16):
    bits = [(index >> 3)&1,(index >> 2)&1,(index >> 1)&1,index&1]
    i_value = qam_levels[tuple(bits[:2])]
    q_value = qam_levels[tuple(bits[2:])]
    _qam_points.append(complex(i_value,q_value)/np.sqrt(10))
    _qam_labels.append(bits)
POINTS["16QAM"] = np.asarray(_qam_points, dtype=np.complex128)
LABELS["16QAM"] = np.asarray(_qam_labels, dtype=np.int64)

def validate_modulation(modulation: str) -> None:
    if modulation not in POINTS:
        raise ValueError(f"Unknown modulation: {modulation}")

def modulate(bits: np.ndarray, modulation: str) -> np.ndarray:
    validate_modulation(modulation)
    flat = np.asarray(bits, dtype=np.int64).reshape(-1)
    k = {"BPSK":1,"QPSK":2,"16QAM":4}[modulation]
    if flat.size % k:
        raise ValueError("Payload bit count must be divisible by the modulation bit width")
    groups = flat.reshape(-1,k)
    weights = 2 ** np.arange(k-1,-1,-1)
    indices = np.sum(groups * weights, axis=-1)
    return POINTS[modulation][indices]

def demodulate(received: np.ndarray, modulation: str) -> np.ndarray:
    validate_modulation(modulation)
    received = np.asarray(received)
    points = POINTS[modulation]
    labels = LABELS[modulation]
    distances = np.abs(received.reshape(-1,1)-points.reshape(1,-1))**2
    detected = labels[np.argmin(distances,axis=-1)]
    return detected.reshape(received.shape + (labels.shape[1],)).reshape(-1, labels.shape[1]) if False else detected
