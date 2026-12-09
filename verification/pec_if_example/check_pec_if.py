"""Compare the archived PEC tiny-facet I/Q with the analytic IF reference."""
import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
m = json.loads((root / "unreal_facet_metadata.json").read_text())
gpu = np.load(root / "unreal_facet_gpu.npy").astype(complex)
f = m["fc_Hz"]
slope = m["bandwidth_Hz"] / m["duration_s"]
t = np.arange(gpu.shape[1]) / m["sample_rate_Hz"]
for row, (distance, side) in zip(gpu, m["rows"]):
    delay = 2 * distance / 299792458.0
    phase = 2 * np.pi * (f * delay + slope * t * delay - slope * delay**2 / 2)
    reference = -1j * side**2 / (8 * np.pi * distance**2) * np.exp(1j * phase)
    error = 20 * np.log10(np.linalg.norm(row - reference) / np.linalg.norm(reference))
    assert error <= -70, error
    print(f"{distance} m, {side:g} m facet: {error:.2f} dB")
