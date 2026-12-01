import numpy as np
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import BallTree
import zarr
import pickle
import os
import sys
import h3

from utils.torch_mlp import TorchMLPRegressor


DATA_DIR = "data"
LATENTS_PATH = os.path.join(DATA_DIR, "latents.zarr")
METADATA_PATH = os.path.join(DATA_DIR, "metadata.pkl")  # written by collect_latents.py, includes CHELSA targets
RESULTS_DIR = os.path.join(DATA_DIR, "results")
SEED = 0
EARTH_RADIUS_KM = 6371.0088  # mean Earth radius


def mean_min_distance_km(lats_from, lons_from, lats_to, lons_to):
    """Mean over the `from` points of the great-circle distance [km] to the nearest `to` point."""
    tree = BallTree(np.radians(np.column_stack([lats_to, lons_to])), metric="haversine")
    distances, _ = tree.query(np.radians(np.column_stack([lats_from, lons_from])), k=1)
    return float(distances.mean() * EARTH_RADIUS_KM)


def assign_h3_blocks(lat, lon, resolution):
    """
    Assign points to H3 spatial blocks.

    Parameters
    ----------
    lat : array-like
        Latitude in degrees
    lon : array-like
        Longitude in degrees
    resolution : int
        H3 resolution (0-15)

    Returns
    -------
    ndarray
        H3 cell IDs
    """

    return [
        h3.latlng_to_cell(
            float(la),
            float(lo),
            resolution
        )
        for la, lo in zip(lat, lon)
    ]


def run_probe(
        latents_root,
        metadata,
        resolution,
        model_name,
        target,
        regressor_type
    ):
    latents = np.asarray(latents_root[:])

    cv = GroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED
    )

    results = []

    lats = np.array([r["center_lat"] for r in metadata])
    lons = np.array([r["center_lon"] for r in metadata])

    groups = np.array(assign_h3_blocks(lats, lons, resolution))

    y = np.array([r[target] for r in metadata]).reshape(-1, 1)

    x_scaler = StandardScaler()
    y_scaler = StandardScaler()

    for i, (train_idx, val_idx) in enumerate(cv.split(latents, y, groups=groups)):
        if regressor_type == "linear":
            regressor = Ridge(alpha=1.0, random_state=SEED+i)
        elif regressor_type == "mlp":
            regressor = TorchMLPRegressor(random_state=SEED+i)

        X_train, X_val = latents[train_idx], latents[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        groups_train = groups[train_idx]

        # Spatial separation of the split: how far each val point is from the nearest train point
        val_train_mean_min_dist_km = mean_min_distance_km(
            lats[val_idx], lons[val_idx], lats[train_idx], lons[train_idx]
        )

        X_train = x_scaler.fit_transform(X_train)
        X_val = x_scaler.transform(X_val)

        y_train_scaled = y_scaler.fit_transform(y_train)

        if regressor_type == "mlp":
            regressor.fit(X_train, y_train_scaled, groups=groups_train)
        else:
            regressor.fit(X_train, y_train_scaled)

        y_pred_train = regressor.predict(X_train).reshape(-1, 1)
        y_pred_val = regressor.predict(X_val).reshape(-1, 1)

        y_pred_train = y_scaler.inverse_transform(y_pred_train)
        y_pred_val = y_scaler.inverse_transform(y_pred_val)

        train_rmse = root_mean_squared_error(
            y_train,
            y_pred_train
        )

        val_rmse = root_mean_squared_error(
            y_val,
            y_pred_val
        )

        train_r2 = r2_score(y_train, y_pred_train)
        val_r2 = r2_score(y_val, y_pred_val)

        results.append({
            "fold": i,
            "model_name": model_name,
            "target": target,
            "resolution": resolution,
            "regressor": regressor_type,
            "train_rmse": train_rmse,
            "val_rmse": val_rmse,
            "train_r2": train_r2,
            "val_r2": val_r2,
            "val_train_mean_min_dist_km": val_train_mean_min_dist_km,
        })

    return results


def main():
    if len(sys.argv) < 2:
        print("Usage: python probe.py <run_id>")
        sys.exit(1)

    run_id = int(sys.argv[1])

    os.makedirs(RESULTS_DIR, exist_ok=True)

    res_path = os.path.join(RESULTS_DIR, f"{run_id}.pkl")
    if os.path.exists(res_path):
        sys.exit(0)

    root = zarr.open(LATENTS_PATH, mode="r")

    with open(METADATA_PATH, "rb") as f:
        metadata = pickle.load(f)
    
    model_names = [
        "terramind_v1_tiny", 
        "terramind_v1_small", 
        "terramind_v1_base", 
        "terramind_v1_large", 
        "thor_v1_tiny",
        "thor_v1_large",
        "prithvi_eo_v2_tiny_tl",
        "prithvi_eo_v2_600_tl",
        "dofa_base_patch16_224",
        "dofa_large_patch16_224",
        "croma_base",
        "croma_large",
        "pixel_stats",
        "loc_baseline"
    ]
    targets = ["bio01", "bio04", "bio12", "bio15"]
    resolutions = [0, 3, 6]

    run_probe_args = []
    for model_name in model_names:
        latents_root = root[model_name]

        for target in targets:
            for regressor_type in ["linear", "mlp"]:
                for resolution in resolutions:
                    run_probe_args.append((
                        latents_root,
                        metadata,
                        resolution,
                        model_name,
                        target,
                        regressor_type
                    ))

    res = run_probe(*run_probe_args[run_id])

    with open(res_path, "wb") as f:
        pickle.dump(res, f)


if __name__ == "__main__":
    main()
