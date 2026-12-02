import numpy as np
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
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
TARGETS = ["bio01", "bio04", "bio12", "bio15"]
# Ridge penalties searched per outer fold (features and target are standardized; ~57k training samples)
RIDGE_ALPHAS = np.logspace(-3, 6, 10)  # 1e-3 .. 1e6; pixel_stats (24 features) chose the old lower edge 0.1
INNER_CV_SPLITS = 5
# Applied to the raw CHELSA values before probing; metrics are computed on the transformed scale.
# bio12 (annual precipitation) is heavily right-skewed (skew 2.27, top 10% of samples = 65% of variance);
# sqrt brings it in line with the other targets (skew 0.74), while log1p overcorrects deserts (skew -1.01).
TARGET_TRANSFORMS = {"bio12": np.sqrt}


def load_target(metadata, target):
    """Probing target as a (n, 1) array, with TARGET_TRANSFORMS applied."""
    y = np.array([r[target] for r in metadata], dtype=np.float64)
    return TARGET_TRANSFORMS.get(target, lambda v: v)(y).reshape(-1, 1)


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


def spatial_cv_predictions(latents, y, groups, regressor_type, split_seed=SEED):
    """Run the spatial CV and yield, per fold, (fold, train_idx, val_idx, y_pred_train, y_pred_val, regressor).

    Predictions are in target units. Shared by probe.py (metrics) and collect_errors.py (per-sample errors).
    `split_seed` sets how the spatial blocks are assigned to folds (the blocks themselves stay the same).
    """
    cv = GroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=split_seed
    )

    x_scaler = StandardScaler()
    y_scaler = StandardScaler()

    for i, (train_idx, val_idx) in enumerate(cv.split(latents, y, groups=groups)):
        if regressor_type == "linear":
            # Tune the ridge penalty on splits of the training data grouped by the same H3 cells as the outer
            # split, so alpha is chosen for transfer to unseen blocks rather than to neighbouring tiles.
            regressor = GridSearchCV(
                Ridge(random_state=SEED+i),
                param_grid={"alpha": RIDGE_ALPHAS},
                cv=GroupKFold(n_splits=INNER_CV_SPLITS, shuffle=True, random_state=SEED+i),
                scoring="neg_mean_squared_error",
            )
        elif regressor_type == "mlp":
            regressor = TorchMLPRegressor(random_state=SEED+i)
        else:
            raise ValueError(f"Unknown regressor type: {regressor_type}")

        X_train = x_scaler.fit_transform(latents[train_idx])
        X_val = x_scaler.transform(latents[val_idx])

        y_train_scaled = y_scaler.fit_transform(y[train_idx])

        # Both use the training groups: the MLP for early stopping, the ridge grid search for its inner splits
        regressor.fit(X_train, y_train_scaled, groups=groups[train_idx])

        if regressor_type == "linear":
            alpha = regressor.best_params_["alpha"]
            if alpha in (RIDGE_ALPHAS[0], RIDGE_ALPHAS[-1]):
                print(f"Warning: fold {i} selected alpha={alpha:g} at the edge of RIDGE_ALPHAS; consider widening it.")

        y_pred_train = y_scaler.inverse_transform(regressor.predict(X_train).reshape(-1, 1))
        y_pred_val = y_scaler.inverse_transform(regressor.predict(X_val).reshape(-1, 1))

        yield i, train_idx, val_idx, y_pred_train, y_pred_val, regressor


def run_probe(
        latents_root,
        metadata,
        resolution,
        model_name,
        target,
        regressor_type
    ):
    latents = np.asarray(latents_root[:])

    results = []

    lats = np.array([r["center_lat"] for r in metadata])
    lons = np.array([r["center_lon"] for r in metadata])

    groups = np.array(assign_h3_blocks(lats, lons, resolution))

    y = load_target(metadata, target)

    for i, train_idx, val_idx, y_pred_train, y_pred_val, regressor in spatial_cv_predictions(
        latents, y, groups, regressor_type
    ):
        y_train, y_val = y[train_idx], y[val_idx]

        # Spatial separation of the split: how far each val point is from the nearest train point
        val_train_mean_min_dist_km = mean_min_distance_km(
            lats[val_idx], lons[val_idx], lats[train_idx], lons[train_idx]
        )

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
            "alpha": regressor.best_params_["alpha"] if regressor_type == "linear" else np.nan,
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
    resolutions = [0, 3, 6]

    run_probe_args = []
    for model_name in model_names:
        latents_root = root[model_name]

        for target in TARGETS:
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
