"""Collect out-of-fold probe predictions per sample for the error maps in plots.ipynb.

Linear probe on TerraMind Large with the H3 resolution-0 spatial split, i.e. the same CV as probe.py.
Each sample lies in exactly one validation fold, so every sample gets one prediction from a probe that
never saw its resolution-0 cell.
"""
import os
import pickle

import numpy as np
import pandas as pd
import zarr

from probe import (
    LATENTS_PATH, METADATA_PATH, DATA_DIR, TARGETS, assign_h3_blocks, load_target, spatial_cv_predictions,
)


MODEL_NAME = "terramind_v1_large"
REGRESSOR = "linear"
RESOLUTION = 0
ERROR_MAP_PATH = os.path.join(DATA_DIR, "error_map.csv")


def main():
    latents = np.asarray(zarr.open(LATENTS_PATH, mode="r")[MODEL_NAME][:])
    with open(METADATA_PATH, "rb") as f:
        metadata = pickle.load(f)

    lats = np.array([r["center_lat"] for r in metadata])
    lons = np.array([r["center_lon"] for r in metadata])
    groups = np.array(assign_h3_blocks(lats, lons, RESOLUTION))

    frames = []
    for target in TARGETS:
        y = load_target(metadata, target)  # bio12 is sqrt-transformed, as in probe.py
        for fold, _, val_idx, _, y_pred_val, regressor in spatial_cv_predictions(latents, y, groups, REGRESSOR):
            frames.append(pd.DataFrame({
                "sample_idx": val_idx,
                "key": [metadata[i]["__key__"] for i in val_idx],
                "lat": lats[val_idx],
                "lon": lons[val_idx],
                "cv_cell": groups[val_idx],
                "fold": fold,
                "target": target,
                "y_true": y[val_idx, 0],
                "y_pred": y_pred_val[:, 0],
                "alpha": regressor.best_params_["alpha"],  # ridge penalty chosen for this fold
            }))

    df = pd.concat(frames, ignore_index=True)
    df["error"] = df["y_pred"] - df["y_true"]

    # Every sample should be predicted exactly once per target
    counts = df.groupby("target")["sample_idx"].agg(["size", "nunique"])
    assert (counts["size"] == len(metadata)).all() and (counts["nunique"] == len(metadata)).all(), counts

    df.to_csv(ERROR_MAP_PATH, index=False)
    print(f"Saved {len(df)} out-of-fold predictions ({MODEL_NAME}, {REGRESSOR}, H3 res {RESOLUTION}) to {ERROR_MAP_PATH}")


if __name__ == "__main__":
    main()
