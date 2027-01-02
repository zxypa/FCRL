"""Forward-only residual encoding for the full and retrospective protocols."""

from runpy import run_path

import numpy as np


def encode(repo, cfg, calibration, residuals, rows, first_score):
    """Normalize on the calibration training split, then retain unlagged states.

    The recurrence advances over the original timeline, including gaps. The
    retrieval estimator applies its lag on the retained timeline afterwards.
    """
    import torch

    torch.set_num_threads(1)
    shift = 1 + cfg["delay"]
    # Reserve the last 10% for validation and one sample for the window offset.
    train = calibration[: -(len(calibration) // 10 + 1)]
    if not len(train) or train[0] > rows[0] or rows[-1] >= len(residuals):
        raise ValueError("Incompatible calibration indices or window")
    fit = np.union1d(train, train + shift)
    if fit[-1] >= first_score:
        raise ValueError("Calibration overlaps the scoring window")
    ref = residuals[fit]
    mean, std = ref.mean(), ref.std()
    if not np.isfinite(mean + std) or std <= 0:
        raise ValueError("Invalid residuals in the calibration split")

    source = repo / "reservoir_conformal_prediction/src/torch_reservoir_computing/reservoir.py"
    Reservoir = run_path(str(source))["Reservoir"]
    p = cfg["reservoir"]
    encoder = Reservoir(
        n_internal_units=p["hidden"], spectral_radius=p["sr"], leak=p["leak"],
        connectivity=p["density"], input_scaling=p["in_scale"], seed=11111,
    )
    out = np.empty((len(rows), residuals.shape[1], p["hidden"]), dtype=np.float32)
    previous = None
    stop = int(rows[-1]) + 1
    for i in range(int(train[0]), stop, 512):
        j = min(i + 512, stop)
        x = (residuals[i:j] - mean) / (std + np.float32(5e-8))
        x = torch.from_numpy(np.nan_to_num(x)).T.unsqueeze(-1)
        states = encoder.get_states(x, bidir=False, initial_state=previous)
        previous = states[:, -1].contiguous()
        a, b = rows.searchsorted([i, j])
        if b > a:
            selected = states.transpose(0, 1)[torch.as_tensor(rows[a:b] - i)].contiguous()
            norm = torch.linalg.norm(selected, dim=-1, keepdim=True)
            selected /= torch.where(torch.isclose(norm, torch.zeros_like(norm)), 1.0, norm)
            out[a:b] = selected.numpy()
    return out
