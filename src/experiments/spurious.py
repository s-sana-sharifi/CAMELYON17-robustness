import numpy as np
import pandas as pd
from pathlib import Path
from src.data.splits import SPLIT_TO_ID, assign_official_split_ids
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
    centers=(0, 1, 2, 3, 4),
):
    if not 0.5 <= rho <= 1.0:
        raise ValueError("rho must be in [0.5, 1.0]")
    if n_samples_per_center <= 0:
        raise ValueError("n_samples_per_center must be positive")
    if n_samples_per_center % 2 != 0:
        raise ValueError("n_samples_per_center must be even")
    if not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be an int")

    centers = tuple(centers)
    if not centers or len(set(centers)) != len(centers):
        raise ValueError("centers must be non-empty and unique")
    if not set(centers).issubset(PREFERRED_TUMOR_BY_CENTER):
        raise ValueError("unknown center in centers")

    missing = {center_col, tumor_col} - set(metadata.columns)
    if missing:
        raise KeyError(f"missing columns: {sorted(missing)}")

    present = set(metadata[center_col].astype(int).unique())
    if present != set(centers):
        raise ValueError(f"metadata must contain exactly centers {sorted(centers)}")

    rng = np.random.default_rng(seed)
    parts = []

    for c in sorted(centers):
        c_df = metadata[metadata[center_col] == c]
        pref = PREFERRED_TUMOR_BY_CENTER[c]

        pools = {
            label: rng.permutation(
                c_df.loc[c_df[tumor_col] == label].index.to_numpy()
            )
            for label in (0, 1)
        }

        if pref is None:
            n_per_class = n_samples_per_center // 2
            if any(len(pool) < n_per_class for pool in pools.values()):
                raise ValueError(f"center {c} does not have enough samples per class")
            selected = [
                pools[0][:n_per_class],
                pools[1][:n_per_class],
            ]
        else:
            n_pref = int(round(n_samples_per_center * rho))
            n_opp = n_samples_per_center - n_pref

            if len(pools[pref]) < n_pref or len(pools[1 - pref]) < n_opp:
                raise ValueError(f"center {c} does not have enough samples for rho={rho}")

            selected = [
                pools[pref][:n_pref],
                pools[1 - pref][:n_opp],
            ]

        parts.append(metadata.loc[np.concatenate(selected)])

    out = pd.concat(parts, axis=0)
    out = out.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    if out[tumor_col].value_counts().to_dict() != {
        0: len(out) // 2,
        1: len(out) // 2,
    }:
        raise ValueError("selected centers do not produce a balanced tumor distribution")

    return out

def prepare_h2_samples(
    metadata,
    output_dir,
    *,
    rhos=(0.50, 0.75, 0.90, 1.00),
    n_samples_per_center,
    repetitions=5,
    seed=42,
):
    required = {"patient", "center", "tumor", "split"}
    missing = required - set(metadata.columns)
    if missing:
        raise KeyError(f"missing columns: {sorted(missing)}")

    if repetitions <= 0:
        raise ValueError("repetitions must be positive")

    if not rhos or len(set(rhos)) != len(rhos):
        raise ValueError("rhos must be non-empty and unique")

    split_ids = assign_official_split_ids(
        metadata["center"].to_numpy(),
        metadata["split"].to_numpy(),
    )

    train = metadata.loc[split_ids == SPLIT_TO_ID["train"]].copy()
    id_val = metadata.loc[split_ids == SPLIT_TO_ID["id_val"]].copy()
    val = metadata.loc[split_ids == SPLIT_TO_ID["val"]].copy()

    if set(train["center"].unique()) != {0, 3, 4}:
        raise ValueError("official training data must contain centers 0, 3, and 4")

    if set(id_val["center"].unique()) != {0, 3, 4}:
        raise ValueError("ID validation data must contain centers 0, 3, and 4")

    if set(val["center"].unique()) != {1}:
        raise ValueError("official OOD validation data must contain center 1")

    train_patients = set(train["patient"])
    if train_patients & (set(id_val["patient"]) | set(val["patient"])):
        raise ValueError("patient leakage between training and validation splits")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    id_val.to_csv(output_dir / "id_val.csv", index=False)
    val.to_csv(output_dir / "val.csv", index=False)

    for repetition in range(repetitions):
        run_seed = seed + repetition

        for rho in rhos:
            sampled = sample_with_center_tumor_alignment(
                train,
                rho=rho,
                n_samples_per_center=n_samples_per_center,
                seed=run_seed,
                centers=(0, 3, 4),
            )

            path = output_dir / (
                f"rep_{repetition:02d}_rho_{rho:.2f}_train.csv"
            )
            sampled.to_csv(path, index=False)