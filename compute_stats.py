"""Compute per-band S2L2A mean/std over the TerraMesh val split.

Used for CROMA's SatMAE-style normalization in collect_latents.py. The published TerraMesh statistics
(terramesh_statistics.yaml, last changed 2025-08) predate the 2026-10 fix of the +1000 DN offset in
reprocessed pre-2022 Sentinel-2 samples, so they don't describe the current data.
"""
import json
import torch
from tqdm import tqdm

from collect_latents import (
    S2L2A_BANDS,
    S2L2A_STATS_PATH,
    TERRAMESH_REVISION,
    check_dataset_revision,
    get_dataloader,
)


def main():
    check_dataset_revision()

    num_bands = len(S2L2A_BANDS)
    count = 0
    mean = torch.zeros(num_bands, dtype=torch.float64)
    m2 = torch.zeros(num_bands, dtype=torch.float64)  # sum of squared deviations

    for batch in tqdm(get_dataloader()):
        x = batch["S2L2A"].to(torch.float64).transpose(0, 1).reshape(num_bands, -1)  # (C, B*H*W)

        # Merge batch statistics into running ones (Chan et al. parallel variance)
        batch_count = x.shape[1]
        batch_mean = x.mean(dim=1)
        batch_m2 = ((x - batch_mean[:, None]) ** 2).sum(dim=1)

        delta = batch_mean - mean
        total = count + batch_count
        mean += delta * batch_count / total
        m2 += batch_m2 + delta ** 2 * count * batch_count / total
        count = total

    std = (m2 / (count - 1)).sqrt()

    stats = {
        "terramesh_revision": TERRAMESH_REVISION,
        "split": "val",
        "bands": S2L2A_BANDS,
        "num_pixels": count,
        "mean": mean.tolist(),
        "std": std.tolist(),
    }
    with open(S2L2A_STATS_PATH, "w") as f:
        json.dump(stats, f, indent=2)

    print(f"Saved S2L2A statistics over {count} pixels to {S2L2A_STATS_PATH}")
    for band, m, s in zip(S2L2A_BANDS, stats["mean"], stats["std"]):
        print(f"{band:16s} mean={m:9.2f} std={s:9.2f}")


if __name__ == "__main__":
    main()
