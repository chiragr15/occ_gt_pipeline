# 3D Occupancy Grid Pipeline (nuScenes, LiDAR-Based)

A modular, Dockerized 3D occupancy ground-truth (GT) generation pipeline built on **nuScenes v1.0-mini**, inspired by Occ3D-style ray carving.

This repository provides:

- Ray-carved **FREE / OCCUPIED / UNKNOWN** voxels  
- Optional multi-sweep LiDAR aggregation  
- Optional semantic occupancy via lidarseg  
- GT invariant validation and hit-agreement verification  
- Visualization (BEV slice / collapsed BEV / LiDAR hit overlay)  
- Lightweight DL pipeline (placeholder model + masked BCE + IoU)  
- Fully reproducible Docker workflow  

For architectural design details, refer to the accompanying **Design Report**.

---

# Repository Structure
```bash
occ_pipeline/
├── Dockerfile
├── requirements.txt
├── pyproject.toml
├── src/occ/
│   ├── cli/            # CLI entrypoints
│   ├── data/           # nuScenes adapter
│   ├── gt/             # GT providers + sweep logic
│   ├── models/         # placeholder model + losses
│   ├── eval/           # GT validation logic
│   └── main/           # types + IO utilities
├── third_party/        # (optional) external model integrations
├── tests/              # workspace for test runs
└── output/             # runtime artifacts (not tracked)
```
---

# Docker Setup (Recommended Workflow)

## Prerequisites

- Docker installed (Docker Desktop or Docker Engine)
- nuScenes dataset downloaded locally (for Binary GT requires `v1.0-mini`,`samples/`,`sweeps/`,`maps/`)
- To enable `--use-samentic`, additionally `lidarseg/v1.0-mini` dataset must be present under the same `dataroot`

---

## 1) Build the Docker Image

From repository root:
```bash
docker build -t occ-pipeline:cpu .
```
## 2) Prepare Dataset and Output Mounts

Create a folder for storing generated outputs:
```bash
mkdir -p output_docker
```
The dataset should be mounted read-only into the container.

# Generating Ground Truth (GT)

##### Main CLI entrypoint:

*python -m occ.cli.generate_gt*

##### Key Configurable Arguments
Argument	Description
```bash
--backend	merged (main ray-carved GT backend)
--num_samples	(Number of nuScenes samples to process)
--num_sweeps	(Number of LiDAR sweeps to aggregate)
--max_sweep_age_sec	(Time threshold for multi-sweep aggregation)
--use_semantic	(Enable semantic occupancy via lidarseg)
--densify_closing_iters	(Morphological closing iterations)
--version	nuScenes version (e.g. v1.0-mini)
```
## 3) Generate Single-Sweep GT
```bash
docker run --rm -it \
  -v /path/to/nuscenes:/data/nuscenes:ro \
  -v $(pwd)/output_docker:/workspace/output \
  occ-pipeline:cpu \
  python -m occ.cli.generate_gt \
    --backend merged \
    --dataroot /data/nuscenes \
    --version v1.0-mini \
    --out_dir /workspace/output/gt_s1 \
    --num_samples 3 \
    --num_sweeps 1
```

This generates single-frame ray-carved occupancy GT.

## 3b) Generate Single-Sweep GT with Semantics (lidarseg required)
```
docker run --rm -it \
  -v /path/to/nuscenes:/data/nuscenes:ro \
  -v $(pwd)/output_docker:/workspace/output \
  occ-pipeline:cpu \
  python -m occ.cli.generate_gt \
    --backend merged \
    --dataroot /data/nuscenes \
    --version v1.0-mini \
    --out_dir /workspace/output/gt_s1_sem \
    --num_samples 3 \
    --num_sweeps 1 \
    --use_semantic
```
This generates single-frame semantic GT using `lidarseg` using the `--use-semantic` arg, outputs files as`*_sem.npz`
## 4) Generate Multi-Sweep GT
```bash
docker run --rm -it \
  -v /path/to/nuscenes:/data/nuscenes:ro \
  -v $(pwd)/output_docker:/workspace/output \
  occ-pipeline:cpu \
  python -m occ.cli.generate_gt \
    --backend merged \
    --dataroot /data/nuscenes \
    --version v1.0-mini \
    --out_dir /workspace/output/gt_s3 \
    --num_samples 3 \
    --num_sweeps 3 \
    --max_sweep_age_sec 0.5
```
Multi-sweep aggregation increases occupancy density and reduces sparsity.

# Validating Generated GT
## 5) Invariant Validation

Checks:

- FREE ∩ OCC = ∅

- FREE ⊂ OBSERVED

- OCC ⊂ OBSERVED

- Ratio statistics (FREE / OCCUPIED / UNKNOWN)

```bash
docker run --rm -it \
  -v $(pwd)/output_docker:/workspace/output \
  occ-pipeline:cpu \
  python -m occ.cli.validate_gt \
    --gt_dir /workspace/output/gt_s1 \
    --max_files 3 
```
## 6) Hit-Agreement Validation

Validates that LiDAR endpoint voxels are marked as OCCUPIED.

**Metric reported:**

**hit_agreement(occ | observed_hits)**

Example:
```bash
FILE=$(ls output_docker/gt_s3 | head -n 1)

docker run --rm -it \
  -v /path/to/nuscenes:/data/nuscenes:ro \
  -v $(pwd)/output_docker:/workspace/output \
  occ-pipeline:cpu \
  python -m occ.cli.validate_hits \
    --gt_file /workspace/output/gt_s3/$FILE \
    --dataroot /data/nuscenes \
    --version v1.0-mini \
    --num_sweeps 3 \
    --max_sweep_age_sec 0.5
```

# Visualizing GT

The visualization CLI supports:

- Single Z BEV slice

- Collapsed BEV (projection along Z)

- LiDAR hit overlay

## 7) Collapsed BEV + Hit Overlay
```bash
docker run --rm -it \
  -v /path/to/nuscenes:/data/nuscenes:ro \
  -v $(pwd)/output_docker:/workspace/output \
  occ-pipeline:cpu \
  python -m occ.cli.visualize_gt \
    --gt_file /workspace/output/gt_s3/$FILE \
    --out_dir /workspace/output/viz \
    --collapse_z \
    --overlay_hits \
    --dataroot /data/nuscenes \
    --version v1.0-mini \
    --num_sweeps 3 \
    --max_sweep_age_sec 0.5
```

# Running the DL Pipeline

The demo script:

- Loads generated GT

- Runs placeholder 3D Conv model
(The placeholder model is randomly initialized and not trained, so binary IoU is expected to be 0)

- Computes masked Binary Cross Entropy

- Computes masked binary IoU

**Example(Binary GT):**
```bash
python -m occ.cli.demo \
  --gt_dir output_docker/gt_s1 \
  --steps 3
```
Configurable Arguments:

- --model:	fbbev, fbocc, protoocc
--steps:	Number of forward passes

**Example(Semantic GT):**
```
docker run --rm -it \
  -v $(pwd)/output_docker:/workspace/output \
  occ-pipeline:cpu \
  python -m occ.cli.demo \
    --gt_dir /workspace/output/gt_s1_sem \
    --steps 3
```
`sem_iou` will display `N/A` unless GT is generated with `--use_semantic` and `lidarseg` is available in the dataset.

This demonstrates how the GT integrates with downstream DL models.


## Typical End-to-End Workflow 

- Build Docker image

- Generate single-sweep GT/multi-sweep GT

- Validate invariants

- Validate hit-agreement

- Visualize BEV + overlays

- Run DL demo forward pass

#### Notes

- The nuScenes dataset is not included in the Docker image.

- The output/ folder is runtime-generated and not tracked.

- Full design explanation and architecture are provided in the Design Report.
