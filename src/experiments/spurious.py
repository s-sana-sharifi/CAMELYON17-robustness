import numpy as np
import pandas as pd

PREFERRED_TUMOR_BY_CENTER = {
    0: 0,
    1: 1,
    2: 0,
    3: 1,
    4: None,
}


def assign_preferred_tumor(metadata, center_col="center"):
    if center_col not in metadata.columns:
        raise KeyError(f"column '{center_col}' not found")

    c = metadata[center_col].astype(int)
    if not c.isin(PREFERRED_TUMOR_BY_CENTER).all():
        raise ValueError("center values must be in {0, 1, 2, 3, 4}")

    return c.map(PREFERRED_TUMOR_BY_CENTER)


def compute_alignment(metadata, center_col="center", tumor_col="tumor"):
    if center_col not in metadata.columns:
        raise KeyError(f"column '{center_col}' not found")
    if tumor_col not in metadata.columns:
        raise KeyError(f"column '{tumor_col}' not found")

    pref = assign_preferred_tumor(metadata, center_col=center_col)
    tumor = metadata[tumor_col].astype(int)
    mask = pref.notna()
    if not mask.any():
        raise ValueError("no non-neutral centers found")

    algn = float((tumor[mask] == pref[mask]).mean())
    return algn


def sample_with_center_tumor_alignment(
    metadata,
    rho,
    n_samples_per_center,
    seed,
    center_col="center",
    tumor_col="tumor",
):
    if not 0.5 <= rho <= 1.0:
        raise ValueError("rho must be in [0.5, 1.0]")
    if n_samples_per_center <= 0:
        raise ValueError("n_samples_per_center must be positive")
    if n_samples_per_center % 2 != 0:
        raise ValueError("n_samples_per_center must be even")
    if not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be an int")

    missing = {center_col, tumor_col} - set(metadata.columns)
    if missing:
        raise KeyError(f"missing columns: {sorted(missing)}")

    present = set(metadata[center_col].astype(int).unique())
    if present != set(PREFERRED_TUMOR_BY_CENTER):
        raise ValueError("metadata must contain all centers {0, 1, 2, 3, 4}")

    rng = np.random.default_rng(seed)
    parts = []

    for c in sorted(PREFERRED_TUMOR_BY_CENTER):
        c_df = metadata[metadata[center_col] == c]
        pref = PREFERRED_TUMOR_BY_CENTER[c]

        if pref is None:
            # center 4 is neutral, force 50/50 split
            half = n_samples_per_center // 2
            p0 = c_df[c_df[tumor_col] == 0]
            p1 = c_df[c_df[tumor_col] == 1]

            if len(p0) < half:
                raise ValueError(f"center {c} doesnt have enough tumor-0 samples")
            if len(p1) < half:
                raise ValueError(f"center {c} doesnt have enough tumor-1 samples")

            i0 = rng.choice(p0.index.to_numpy(), size=half, replace=False)
            i1 = rng.choice(p1.index.to_numpy(), size=half, replace=False)
            sel = np.concatenate([i0, i1])
        else:
            opp = 1 - pref
            pref_pool = c_df[c_df[tumor_col] == pref]
            opp_pool = c_df[c_df[tumor_col] == opp]

            n_pref = int(round(n_samples_per_center * rho))
            n_opp = n_samples_per_center - n_pref

            if len(pref_pool) < n_pref:
                raise ValueError(f"center {c} doesnt have enough prefered-tumor samples")
            if len(opp_pool) < n_opp:
                raise ValueError(f"center {c} doesnt have enough opposite-tumor samples")

            i_pref = rng.choice(pref_pool.index.to_numpy(), size=n_pref, replace=False)
            i_opp = rng.choice(opp_pool.index.to_numpy(), size=n_opp, replace=False)
            sel = np.concatenate([i_pref, i_opp])

        parts.append(metadata.loc[sel])

    out = pd.concat(parts, axis=0)
    out = out.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return out