import numpy as np
import pandas as pd


def sample_patches_by_patient(metadata, n_samples, seed, patient_col="patient"):
    if patient_col not in metadata.columns:
        raise KeyError(f"column '{patient_col}' not in metadata")

    if n_samples <= 0:
        raise ValueError("n_samples must be positive")

    if not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be an int")

    cnts = metadata[patient_col].value_counts()
    bad = cnts[cnts < n_samples]
    if not bad.empty:
        raise ValueError(f"some patients have fewer than {n_samples} patches: {bad.to_dict()}")

    rng = np.random.default_rng(seed)
    idxs = []

    # preserve patient order from dataframe so sampling stays deterministic
    for p in metadata[patient_col].drop_duplicates():
        p_idx = metadata.index[metadata[patient_col] == p].to_numpy()
        chosen = rng.choice(p_idx, size=n_samples, replace=False)
        idxs.extend(chosen.tolist())

    out = metadata.loc[idxs].copy()
    return out