#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=10:00:00
#SBATCH --account=plgcredibleai2026-gpu-gh200
#SBATCH --partition=plgrid-gpu-gh200
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

ml Python/3.11.5

export XDG_CACHE_HOME=$SCRATCH/.cache
export HF_TOKEN=$(cat ~/.hf_token)

mkdir -p $SCRATCH/terramind_probing
cd $SCRATCH/terramind_probing
cp -rf ~/terramind_probing/* .

python -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt

# Pinned to the revision after the 2026-10 Sentinel-2 offset fix; keep in sync with TERRAMESH_REVISION in
# collect_latents.py. Re-running this updates an older local copy in place (changed shards are re-downloaded).
TERRAMESH_REVISION=ada84038b9d383d44e62fd2ee71a7535e112489e
hf download ibm-esa-geospatial/TerraMesh --repo-type dataset --revision $TERRAMESH_REVISION \
    --include "val/S2L2A/*" --include "val/DEM/*" --include "val_metadata.parquet" --local-dir data/TerraMesh
