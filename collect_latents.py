import os
import sys
import json
import functools
import braceexpand
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from terratorch import BACKBONE_REGISTRY
import torch
from torchvision.transforms.functional import center_crop
import albumentations as A
from albumentations.pytorch import ToTensorV2
from vendor.terramesh import build_terramesh_dataset, Transpose, MultimodalTransforms, split_files
from vendor.use_croma import PretrainedCROMA
import zarr
import pickle
import rasterio
import subprocess
import thor_terratorch_ext
from tqdm import tqdm


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATASET_PATH = "data/TerraMesh"
DATA_DIR = "data"
ZARR_PATH = os.path.join(DATA_DIR, "latents.zarr")
META_PATH = os.path.join(DATA_DIR, "metadata.pkl")
S2L2A_STATS_PATH = os.path.join(DATA_DIR, "s2l2a_stats.json")  # written by compute_stats.py

# CHELSA v2.1 bioclimatic variables (1981-2010) sampled at each tile center as probing targets.
# Value = raw * scale + offset (from the GeoTIFF metadata) * extra factor.
CHELSA_PATH_TEMPLATE = os.path.join(DATA_DIR, "CHELSA_{var}_1981-2010_V.2.1.tif")
# CHELSA V2.1 on the current CHELSA host (re-tagged files that declare no-data = 65535).
# Not the older bucket os.zhdk.cloud.switch.ch/chelsav2/.../CHELSA_bio12_...: its bio12 is stored x10 as uint16
# (scale 0.1), so everything above 6553.5 mm/yr is capped at 65535 (110 TerraMesh val centers, true values up to
# 12,574 mm), and its files declare no no-data value. add_chelsa_targets() rejects such files.
CHELSA_URL_TEMPLATE = (
    "https://os.unil.cloud.switch.ch/chelsa02/chelsa/global/bioclim/{var}/1981-2010/CHELSA_{var}_1981-2010_V.2.1.tif"
)
CHELSA_VARS = {
    "bio01": 1.0,   # annual mean temperature [°C]
    "bio04": 0.01,  # temperature seasonality, stored as °C/100 -> std of monthly means [°C]
    "bio12": 1.0,   # annual precipitation [kg m-2 year-1]
    "bio15": 1.0,   # precipitation seasonality [coefficient of variation, %]
}

# TerraMesh dataset revision this pipeline expects (keep in sync with --revision in scripts/setup.sh).
# The 2026-10-22 re-upload removed a +1000 DN offset from reprocessed pre-2022 MajorTom Sentinel-2 samples
# (~53% of the val split); copies downloaded before that give shifted inputs to every model.
TERRAMESH_REVISION = "ada84038b9d383d44e62fd2ee71a7535e112489e"

METADATA_KEYS = ["__key__", "__url__", "center_lon", "center_lat", "time_S2L2A"]
MODELS = [
    "terramind_v1_tiny", 
    "terramind_v1_small", 
    "terramind_v1_base", 
    "terramind_v1_large", 
    "thor_v1_tiny",
    "thor_v1_large",
    "prithvi_eo_v2_tiny_tl",  # smallest Prithvi EO v2 with pretrained weights
    # TL = pretrained with time/location embeddings (dropped with p=0.1). We never pass coords, since
    # giving the model the location would leak it into the spatial-transfer probes.
    "prithvi_eo_v2_600_tl",
    "dofa_base_patch16_224",  # smallest DOFA with pretrained weights (no small weights published)
    "dofa_large_patch16_224",
    "croma_base",
    "croma_large",
    "pixel_stats",  # Added pixel_stats as a model for comparison
    "loc_baseline"
]
LATENT_DIMS_DICT = {
    "terramind_v1_tiny": 192,
    "terramind_v1_small": 384,
    "terramind_v1_base": 768,
    "terramind_v1_large": 1024,
    "thor_v1_tiny": 192,
    "thor_v1_large": 1024,
    "prithvi_eo_v2_tiny_tl": 192,
    "prithvi_eo_v2_600_tl": 1280,
    "dofa_base_patch16_224": 768,
    "dofa_large_patch16_224": 1024,
    "croma_base": 768,
    "croma_large": 1024,
    "pixel_stats": 24,  # 12 means + 12 stds
    "loc_baseline": 3, # 3 coordinates (lat, lon, elevation)
}

S2L2A_BANDS = [
    "COASTAL_AEROSOL",  # B1
    "BLUE",             # B2
    "GREEN",            # B3
    "RED",              # B4
    "RED_EDGE_1",       # B5
    "RED_EDGE_2",       # B6
    "RED_EDGE_3",       # B7
    "NIR_BROAD",        # B8
    "NIR_NARROW",       # B8A
    "WATER_VAPOR",      # B9
    "SWIR_1",           # B11
    "SWIR_2",           # B12
]

TERRAMIND_V1_MEANS = [
    1390.458,
    1503.317,
    1718.197,
    1853.91,
    2199.1,
    2779.975,
    2987.011,
    3083.234,
    3132.22,
    3162.988,
    2424.884,
    1857.648,
]
TERRAMIND_V1_STDS = [
    2106.761,
    2141.107,
    2038.973,
    2134.138,
    2085.321,
    1889.926,
    1820.257,
    1871.918,
    1753.829,
    1797.379,
    1434.261,
    1334.311,
]
TERRAMIND_V1_CROP_SIZE = 224

THOR_MEANS = [
    0.182569,  # COASTAL_AEROSOL (B1)
    0.176620,  # BLUE (B2)
    0.195923,  # GREEN (B3)
    0.213948,  # RED (B4)
    0.263378,  # RED_EDGE_1 (B5)
    0.300818,  # RED_EDGE_2 (B6)
    0.313144,  # RED_EDGE_3 (B7)
    0.308133,  # NIR_BROAD (B8)
    0.320993,  # NIR_NARROW (B8A)
    0.322589,  # WATER_VAPOR (B9)
    0.221550,  # SWIR_1 (B11)
    0.175772,  # SWIR_2 (B12)
]
THOR_STDS = [
    0.282463,  # COASTAL_AEROSOL (B1)
    0.264520,  # BLUE (B2)
    0.252949,  # GREEN (B3)
    0.259180,  # RED (B4)
    0.272771,  # RED_EDGE_1 (B5)
    0.248175,  # RED_EDGE_2 (B6)
    0.235432,  # RED_EDGE_3 (B7)
    0.226434,  # NIR_BROAD (B8)
    0.223274,  # NIR_NARROW (B8A)
    0.235857,  # WATER_VAPOR (B9)
    0.171606,  # SWIR_1 (B11)
    0.156223,  # SWIR_2 (B12)
]
THOR_CROP_SIZE = 240

PRITHVI_V2_MEANS = [1087.0, 1342.0, 1433.0, 2734.0, 1958.0, 1363.0]
PRITHVI_V2_STDS = [2248.0, 2179.0, 2178.0, 1850.0, 1242.0, 1049.0]
PRITHVI_V2_BANDS = [
    "BLUE",             # B2
    "GREEN",            # B3
    "RED",              # B4
    "NIR_NARROW",       # B8A
    "SWIR_1",           # B11
    "SWIR_2",           # B12
]
PRITHVI_V2_CROP_SIZE = 224

DOFA_MEANS = [114.1099739 , 114.81779093, 126.63977424,  84.33539309,
              97.84789168, 103.94461911, 101.435633, 72.32804172,
              56.66528851]
DOFA_STDS = [77.84352553, 69.96844919, 67.42465279, 64.57022983, 61.72545487,
             61.34187099, 60.29744676, 47.88519516, 42.55886798]
DOFA_BANDS = ["RED", "GREEN", "BLUE", "RED_EDGE_1", "RED_EDGE_2", "RED_EDGE_3", "NIR_BROAD", "SWIR_1", "SWIR_2"]
DOFA_CROP_SIZE = 224
# Map S2L2A DN to the 8-bit scale that DOFA's S2 mean/std assume.
# Sources:
#  - DOFA_MEANS/DOFA_STDS and band order (wavelengths 0.665, 0.56, 0.49, 0.705, 0.74, 0.783, 0.842, 1.61, 2.19):
#    DOFA README, https://github.com/zhu-xlab/DOFA (loader reads 8-bit PNGs, no scaling before Normalize).
#  - Same 9 bands/order as SatlasPretrain Sentinel-2 (tci=B04,B03,B02 + B05,B06,B07,B08,B11,B12), whose models
#    scale them by [255]*3 + [8160]*6: torchgeo/models/swin.py (_satlas_sentinel2_bands, _std) and
#    torchgeo/datasets/satlas.py (bands['sentinel2']).
#  - RGB = ESA TCI encoding. ESA SentiWiki glossary, "True Colour Images (TCI)",
#    https://sentiwiki.copernicus.eu/web/glossary : values coded 1-255 (0 = No Data); 255 corresponds to
#    4563 DN for L1C / 3500 DN for L2A, i.e. reflectance 0.3563 / 0.25 (DN include the +1000 offset of PB >= 04.00).
#    Satlas uses L1C, so 255 <-> reflectance 0.3563; TerraMesh S2L2A DN are reflectance * 10000.
#    (The S2 Product Specification Document, issue 15.0 sec. 3.24, defines the TCI file format only.)
# Inferred, not confirmed by a primary source:
#  - non-RGB bands: 8-bit = DN / 32, from 8160 = 255 * 32.
# Empirical check: with these factors the published (pre-fix) TerraMesh S2L2A band means land within
# +/-0.28 std of DOFA_MEANS.
DOFA_SATLAS_SCALE = [255.0 / 3563.0] * 3 + [1.0 / 32.0] * 6

CROMA_WEIGHTS_LINK_TEMPLATE = "https://huggingface.co/antofuller/CROMA/resolve/main/CROMA_{size}.pt"
CROMA_WEIGHTS_PATH_TEMPLATE = os.path.join(DATA_DIR, "croma_{size}.pt")
CROMA_CROP_SIZE = 120


def check_dataset_revision(modalities=("S2L2A", "DEM"), split="val"):
    """Fail unless every shard we read was downloaded at TERRAMESH_REVISION.

    `hf download --local-dir` records the commit of each file in .cache/huggingface/download/<path>.metadata.
    """
    rel_paths = [f"{split}_metadata.parquet"]  # sample list, used to count skipped samples
    for modality in modalities:
        for pattern in split_files["combined"][split]:
            rel_paths += [os.path.join(split, modality, shard) for shard in braceexpand.braceexpand(pattern)]

    problems = []
    for rel_path in rel_paths:
        meta_path = os.path.join(DATASET_PATH, ".cache", "huggingface", "download", rel_path + ".metadata")
        if not os.path.exists(os.path.join(DATASET_PATH, rel_path)) or not os.path.exists(meta_path):
            problems.append(f"{rel_path}: missing")
            continue
        with open(meta_path) as f:
            commit = f.readline().strip()
        if commit != TERRAMESH_REVISION:
            problems.append(f"{rel_path}: revision {commit[:8]}")

    if problems:
        raise RuntimeError(
            f"{len(problems)} TerraMesh files are missing or not at revision {TERRAMESH_REVISION[:8]} "
            f"(e.g. {problems[:3]}). Re-run scripts/setup.sh to download the pinned revision."
        )


@functools.cache
def load_s2l2a_stats():
    """Per-band S2L2A mean/std of the probed data, used for CROMA's SatMAE-style normalization.

    The published terramesh_statistics.yaml predates the offset fix, so compute_stats.py recomputes them.
    """
    if not os.path.exists(S2L2A_STATS_PATH):
        raise FileNotFoundError(f"{S2L2A_STATS_PATH} not found. Run compute_stats.py first.")
    with open(S2L2A_STATS_PATH) as f:
        stats = json.load(f)
    if stats["terramesh_revision"] != TERRAMESH_REVISION:
        raise RuntimeError(
            f"{S2L2A_STATS_PATH} was computed on TerraMesh revision {stats['terramesh_revision'][:8]}, "
            f"expected {TERRAMESH_REVISION[:8]}. Re-run compute_stats.py."
        )
    assert stats["bands"] == S2L2A_BANDS, "Band order in the stats file does not match S2L2A_BANDS."
    return stats["mean"], stats["std"]


def pixel_stats(x):
    mean = x.mean(dim=[2, 3])
    std = x.std(dim=[2, 3])

    return torch.cat([mean, std], dim=1)


def load_model(model_name):
    if model_name.startswith("terramind_v1_"):
        model = BACKBONE_REGISTRY.build(
            model_name,
            pretrained=True,
            modalities=["S2L2A"],
            merge_method='mean'
        )
    elif model_name.startswith("thor_v1_"):
        model = BACKBONE_REGISTRY.build(
            model_name,
            pretrained=True,
            model_bands=S2L2A_BANDS,
            input_params=dict(  # Optional input parameters to customize
                ground_covers=[
                    2400
                ],  # Ground cover in meters (typically input image size [px] * input image resolution)
                flexivit_patch_size_seqs=[8],  # Patch size in pixels
            ),
            merge_method='mean'
        )
    elif model_name.startswith("prithvi_eo_v2_"):
        model = BACKBONE_REGISTRY.build(
            model_name,
            pretrained=True,
        )
    elif model_name.startswith("dofa_"):
        model = BACKBONE_REGISTRY.build(
            model_name,
            pretrained=True,
            model_bands=DOFA_BANDS,
        )
    elif model_name in ["croma_base", "croma_large"]:
        size = model_name.removeprefix("croma_")
        weights_path = CROMA_WEIGHTS_PATH_TEMPLATE.format(size=size)
        if not os.path.exists(weights_path):
            weights_link = CROMA_WEIGHTS_LINK_TEMPLATE.format(size=size)
            print(f"Downloading CROMA weights from {weights_link}...")
            subprocess.run(["wget", "-O", weights_path, weights_link], check=True)
        model = PretrainedCROMA(pretrained_path=weights_path, size=size, modality='optical', image_resolution=CROMA_CROP_SIZE)
    elif model_name in ["pixel_stats", "loc_baseline"]:
        return None
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    model.to(DEVICE)
    model.eval()

    return model


def satmae_normalize(x, means, stds):
    # taken from SatMAE and SeCo: map [mean - 2*std, mean + 2*std] to [0, 1] per channel.
    # Uses fixed dataset statistics so each sample's normalization is independent of its batch.
    x = x.float()
    means = torch.tensor(means, device=x.device).view(1, -1, 1, 1)
    stds = torch.tensor(stds, device=x.device).view(1, -1, 1, 1)

    min_values = means - 2 * stds
    max_values = means + 2 * stds

    x = (x - min_values) / (max_values - min_values)
    return torch.clip(x, 0, 1)


def prepare_input(input, model_name):
    if model_name.startswith("terramind_v1_"):
        input = center_crop(input, TERRAMIND_V1_CROP_SIZE)
        means = torch.tensor(TERRAMIND_V1_MEANS, device=input.device).view(1, -1, 1, 1)
        stds = torch.tensor(TERRAMIND_V1_STDS, device=input.device).view(1, -1, 1, 1)
        input = (input - means) / stds
    elif model_name.startswith("prithvi_eo_v2_"):
        indices = [S2L2A_BANDS.index(band) for band in PRITHVI_V2_BANDS]
        input = input[:, indices, :, :]
        input = center_crop(input, PRITHVI_V2_CROP_SIZE)
        means = torch.tensor(PRITHVI_V2_MEANS, device=input.device).view(1, -1, 1, 1)
        stds = torch.tensor(PRITHVI_V2_STDS, device=input.device).view(1, -1, 1, 1)
        input = (input - means) / stds
    elif model_name.startswith("thor_v1_"):
        input = center_crop(input, THOR_CROP_SIZE)
        input = input / 10000.0
        means = torch.tensor(THOR_MEANS, device=input.device).view(1, -1, 1, 1)
        stds = torch.tensor(THOR_STDS, device=input.device).view(1, -1, 1, 1)
        input = (input - means) / stds
    elif model_name.startswith("dofa_"):
        indices = [S2L2A_BANDS.index(band) for band in DOFA_BANDS]
        input = input[:, indices, :, :]
        input = center_crop(input, DOFA_CROP_SIZE)
        scale = torch.tensor(DOFA_SATLAS_SCALE, device=input.device).view(1, -1, 1, 1)
        input = torch.clamp(input * scale, 0.0, 255.0)
        means = torch.tensor(DOFA_MEANS, device=input.device).view(1, -1, 1, 1)
        stds = torch.tensor(DOFA_STDS, device=input.device).view(1, -1, 1, 1)
        input = (input - means) / stds
    elif model_name.startswith("croma_"):
        input = center_crop(input, CROMA_CROP_SIZE)
        means, stds = load_s2l2a_stats()
        input = satmae_normalize(input, means, stds)
    elif model_name in ["pixel_stats", "loc_baseline"]:
        pass
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    input = input.to(DEVICE)
    return input

@torch.no_grad()
def get_latents(model, input, model_name, metadata):
    if model_name.startswith("croma_"):
        latents = model(optical_images=input)["optical_GAP"].cpu().numpy()
    elif model_name.startswith("thor_v1_"):
        latents = model(input)[-1].mean(dim=[2, 3]).cpu().numpy()
    elif model_name == "pixel_stats":
        latents = pixel_stats(input).cpu().numpy()
    elif model_name == "loc_baseline":
        latents = torch.tensor([[meta["center_lat"], meta["center_lon"], meta["elevation"]] for meta in metadata], dtype=torch.float32).cpu().numpy()
    elif model_name.startswith(("prithvi_eo_v2_", "dofa_")):
        # Token 0 is the CLS token; mean-pool over patch tokens only
        latents = model(input)[-1][:, 1:, :].mean(dim=1).cpu().numpy()
    elif model_name.startswith("terramind_v1_"):
        # No CLS token; register tokens (none in v1) are already stripped by the backbone
        latents = model(input)[-1].mean(dim=1).cpu().numpy()
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    return latents


def get_dataloader():
    val_transform = MultimodalTransforms(
        transforms=A.Compose([  # We use albumentations because of the shared transform between image modalities
            # Convert data to channel last (expected shape from albumentations)
            Transpose([1, 2, 0]),
            ToTensorV2(),  # Convert to tensor and back to channel first
        ],
            is_check_shapes=False,  # Not needed because of aligned data in TerraMesh
            additional_targets={m: "image" for m in ["S2L2A", "DEM", "cloud_mask"]}  # Specify additional modalities to transform
        ),
        non_image_modalities=["__key__", "__url__", "center_lon", "center_lat", "time_S2L2A"],  # Additional non-image keys
    )

    dataset = build_terramesh_dataset(
        path=DATASET_PATH,
        modalities=["S2L2A", "DEM"],
        split="val",
        transform=val_transform,
        shuffle=False,
        return_metadata=True,
        batch_size=128,
    )

    return DataLoader(dataset, batch_size=None, num_workers=16, persistent_workers=True, prefetch_factor=2)


def ensure_chelsa_files():
    """Download any missing CHELSA rasters."""
    for var in CHELSA_VARS:
        path = CHELSA_PATH_TEMPLATE.format(var=var)
        if os.path.exists(path):
            continue

        url = CHELSA_URL_TEMPLATE.format(var=var)
        print(f"Downloading CHELSA {var} from {url}...")
        tmp_path = path + ".part"  # only renamed once complete, so an interrupted download is retried
        try:
            subprocess.run(["wget", "-q", "-O", tmp_path, url], check=True)
        except BaseException:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise
        os.replace(tmp_path, path)


def report_skipped_samples(metadatas, split="val"):
    """Compare processed samples per shard with TerraMesh's sample list.

    The loader (vendor/terramesh.py, multi_tarfile_samples) only warns and skips the rest of a shard when
    reading it fails, so the run can finish with fewer samples than the dataset has.
    """
    expected = pd.read_parquet(
        os.path.join(DATASET_PATH, f"{split}_metadata.parquet"), columns=["tar"]
    )["tar"].value_counts()
    processed = pd.Series([os.path.basename(meta["__url__"]) for meta in metadatas]).value_counts()
    shards = expected.index.union(processed.index)
    diff = processed.reindex(shards, fill_value=0) - expected.reindex(shards, fill_value=0)

    print(f"Samples: {len(metadatas)} processed, {expected.sum()} in TerraMesh {split}.")
    skipped, extra = -diff[diff < 0], diff[diff > 0]
    if len(skipped):
        print(f"Warning: {skipped.sum()} samples skipped in {len(skipped)} shards "
              f"(see loader warnings above): {skipped.sort_values(ascending=False).to_dict()}")
    if len(extra):
        print(f"Warning: more samples than expected in {len(extra)} shards: {extra.to_dict()}")


def add_chelsa_targets(metadatas):
    """Sample each CHELSA variable at the tile centers and store it in the metadata dicts (in place)."""
    coords = [(meta["center_lon"], meta["center_lat"]) for meta in metadatas]
    lons, lats = np.array(coords).T

    for var, factor in CHELSA_VARS.items():
        path = CHELSA_PATH_TEMPLATE.format(var=var)
        with rasterio.open(path) as src:
            assert src.crs.to_epsg() == 4326, f"Expected CHELSA {var} in EPSG:4326, got {src.crs}"
            if src.nodata is None:
                raise ValueError(
                    f"{path} declares no no-data value, so it is likely from the older CHELSA bucket "
                    f"(whose bio12 caps values at 6553.5 mm/yr). Delete it to re-download from {CHELSA_URL_TEMPLATE}."
                )
            raw = np.array([value[0] for value in src.sample(coords)], dtype=np.float64)
            values = (raw * src.scales[0] + src.offsets[0]) * factor

            # No-data pixels and points outside the raster (CHELSA ends at 84°N; rasterio returns 0 there)
            bounds = src.bounds
            invalid = (raw == src.nodata) | ~(
                (lons >= bounds.left) & (lons < bounds.right) & (lats > bounds.bottom) & (lats <= bounds.top)
            )
            if invalid.any():
                print(f"Warning: {invalid.sum()} tile centers have no CHELSA {var} value; set to NaN.")
                values[invalid] = np.nan

        for meta, value in zip(metadatas, values, strict=True):
            meta[var] = float(value)


def update_chelsa_targets():
    """Recompute the CHELSA targets in an existing metadata.pkl, without re-extracting latents."""
    ensure_chelsa_files()
    with open(META_PATH, "rb") as f:
        metadatas = pickle.load(f)
    add_chelsa_targets(metadatas)
    with open(META_PATH, "wb") as f:
        pickle.dump(metadatas, f)
    print(f"Updated CHELSA targets for {len(metadatas)} samples in {META_PATH}")


def main():
    if "--chelsa-only" in sys.argv[1:]:
        update_chelsa_targets()
        return

    os.makedirs(DATA_DIR, exist_ok=True)

    # Fail before overwriting existing latents
    check_dataset_revision()
    ensure_chelsa_files()
    if any(model_name.startswith("croma_") for model_name in MODELS):
        load_s2l2a_stats()

    root = zarr.open(ZARR_PATH, mode="w")
    root.attrs["terramesh_revision"] = TERRAMESH_REVISION

    for model_name in MODELS:
        latent_dim = LATENT_DIMS_DICT[model_name]

        root.create_dataset(
            model_name,
            shape=(0, latent_dim),
            chunks=(1024, latent_dim),
            dtype=np.float32,
        )

    dataloader = get_dataloader()
    model_dict = {model_name: load_model(model_name) for model_name in MODELS}

    metadatas = []
    with torch.no_grad():
        for batch in tqdm(dataloader):
            dems = batch['DEM']
            metadata = [{key: batch[key][i] for key in METADATA_KEYS} for i in range(len(dems))]

            for meta, dem in zip(metadata, dems, strict=True):
                C, H, W = dem.shape
                assert C == 1, f"Expected DEM to have 1 channel, but got {C} channels."
                elevation = dem[0, H // 2, W // 2].item()  # Get the elevation at the center pixel

                meta['elevation'] = elevation
                for key in meta.keys():
                    if hasattr(meta[key], "item"):
                        meta[key] = meta[key].item()
                metadatas.append(meta)

            input = batch['S2L2A'].float()
            for model_name in MODELS:
                prepared_input = prepare_input(input, model_name)
                latents = get_latents(model_dict[model_name], prepared_input, model_name, metadata)
                root[model_name].append(latents)

    add_chelsa_targets(metadatas)

    with open(META_PATH, "wb") as f:
        pickle.dump(metadatas, f)

    print(f"Latents saved to {ZARR_PATH} and metadata saved to {META_PATH}")
    report_skipped_samples(metadatas)


if __name__ == "__main__":
    main()
