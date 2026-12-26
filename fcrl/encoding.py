"""Encode the retrospective windows using the external ResCP reservoir."""
from pathlib import Path
from runpy import run_path

import numpy as np


def retrospective_states(repo, cfg, indices, residuals, first, stop):
    """Return unshifted states on [first, stop); the expert applies the lag.

    Use the full unmasked input residual series, with NaN at absent indices.
    The calibration split determines the normalization and the start of the
    recurrence. Only the final window and its expert history are retained.
    """
    import torch

    offset = 1 + cfg["delay"]
    cal = indices["calib_indices"]
    keep = np.isin(cal, indices["valid_input_indices"])
    keep &= np.isin(cal + offset, indices["valid_target_indices"])
    keep &= ~np.isin(cal, indices["test_indices"])
    cal = cal[keep]
    # Exclude the last 10% for validation and one sample for the window offset.
    train = cal[: -(len(cal) // 10 + 1)]
    if not len(train) or not train[0] <= first < stop <= len(residuals):
        raise ValueError("Incompatible calibration indices or window")
    fit = np.union1d(train, train + offset)
    if fit[-1] >= cfg["retrospective"][0]:
        raise ValueError("Calibration overlaps the scoring window")
    r = np.asarray(residuals, dtype=np.float32)
    ref = r[fit]
    mean, std = ref.mean(), ref.std()
    if not np.isfinite(mean + std) or std <= 0:
        raise ValueError("Invalid residuals in the calibration split")
    origin = int(train[0])
    x = (r[origin:stop] - mean) / (std + np.float32(5e-8))
    x = torch.from_numpy(np.nan_to_num(x)).T.unsqueeze(-1)

    # Use just the encoder from a trusted local ResCP checkout.
    source = Path(repo) / "reservoir_conformal_prediction/src/torch_reservoir_computing/reservoir.py"
    Reservoir = run_path(str(source))["Reservoir"]
    p = cfg["reservoir"]
    encoder = Reservoir(
        n_internal_units=p["hidden"], spectral_radius=p["sr"], leak=p["leak"],
        connectivity=p["density"], input_scaling=p["in_scale"], seed=11111,
    )
    # Carry the unnormalized state across chunks, including the calibration
    # history before first. Retain only the states required for retrieval.
    out = torch.empty((stop - first, r.shape[1], p["hidden"]), dtype=torch.float32)
    previous = None
    for i in range(origin, stop, 1024):
        j = min(i + 1024, stop)
        states = encoder.get_states(
            x[:, i - origin : j - origin], bidir=False, initial_state=previous
        )
        previous = states[:, -1].contiguous()
        if j > first:
            a = max(i, first)
            out[a - first : j - first] = states[:, a - i :].transpose(0, 1)
    norm = torch.linalg.norm(out, dim=-1, keepdim=True)
    out /= torch.where(torch.isclose(norm, torch.zeros_like(norm)), 1.0, norm)
    return out.numpy()
