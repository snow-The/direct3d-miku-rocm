# Tested environment

| Item | Value |
|---|---|
| GPU | AMD Radeon RX 9060 XT, 16 GB VRAM (15.81 GiB visible) |
| Host | Windows 11 + WSL2 Ubuntu |
| Host RAM | 32.8 GB visible to WSL, 8 GB swap |
| PyTorch | `2.14.0+rocm10.0.0` |
| HIP | `7.15.26333` (venv hipcc) |
| System ROCm headers | `/opt/rocm/core-10.2/include`, `/opt/rocm/core-10.2/include/hipccl` |
| MIKU upstream commit | `1d553b1` ("Use 10 PBR steps for Base and Turbo") |
| Direct3D-V3 upstream commit | `9429fd8` ("Fix partial triangulation in mesh hole filling") |

## Environment variables used for the tested MIKU runs

```bash
export PYTHONPATH=/path/to/MIKU:/path/to/miku-deps
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
```

Do **not** set `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True` on this stack: it caused
`torch.AcceleratorError: CUDA error: invalid argument` during the renderer `.to(cuda)` step.

## MIKU dependency notes

The tested venv was Python 3.14 with `torch 2.14.0+rocm10.0.0`. Additional packages were
side-loaded into `/path/to/miku-deps`: `diffusers 0.37.0`, `xatlas 0.0.11`, `numba 0.68.1`,
`llvmlite 0.50`, `gdown 7.0.1`, `beautifulsoup4`; `peft 0.20.0`, `tokenizers 0.23.1`,
`transformers 5.16.1` were already present.

The native visibility kernel is compiled on first use by `torch.utils.cpp_extension.load`.
The patch sets `ROCM_HOME=/opt/rocm/core-10.2` and `PYTORCH_ROCM_ARCH=gfx1200` by default
when `torch.version.hip` is set. On a different gfx target, override `PYTORCH_ROCM_ARCH`
and the include paths in `miku/surface/raster.py`.

## Measured runs

### MIKU kaguya full (albedo → MR → UV bake → inpaint → GLB)

- `rc=0`, wall **289.9 s**; `stages.json`: albedo 109.8 s, PBR 139.2 s.
- VRAM peak **13,870 MB** used / min free 2,320 MB (total 16,191 MB).
- RAM min available **7,576 MB**; swap free 8,189 MB (unused); guard not triggered.
- Output GLB 5,805,860 B; 49,998 faces, 149,870 verts, UV, PBRMaterial,
  baseColorTexture + metallicRoughnessTexture.
- PBR `inference_report.json`: status passed, dino_linear_verified true, steps 10,
  bfloat16, nonpack, prediction_finite true, peak CUDA memory 11,890 MiB.
- Visual QA: albedo pale/washed out, low contrast, blurry, pink patches; roughness mean
  92.2/255, metallic mean 0.4/255. Not production-ready.

### MIKU axe `--albedo-only`

- `rc=0`, wall **256.5 s**; VRAM peak 12,194 MB; RAM peak 31,055 MB (before the
  text-encoder release patch was added). Output GLB 5,583,164 B; 50,000 faces, 33,795 verts,
  UV, PBRMaterial, baseColorTexture only.

### Direct3D-V3 1.1 geometry (ROCm)

- 512→1024 cascade, 15 steps, CFG 4.0, seed 2026, bf16, streamed blocks.
- kaguya nude 1024: 726,761 verts / 1,453,634 faces, watertight True, 5 components,
  342 degenerate faces; wall 125.66 s; VRAM peak 4.348 GB.
- 3/4-view + hair reference, `--target-faces 50000`: wall 111.34 s; raw 1024 mesh
  730,912 v / 1,462,248 f → built-in pyfqmr simplify → 24,859 verts / 50,000 faces;
  VRAM peak 5.382 GB; output POSITION-only GLB (no UV). Topology after welding:
  111 components, 0 boundary edges, 74,697 manifold edges, 150 non-manifold (>2) edges,
  watertight False. Generated hair was a short bob, not the long hair in the reference;
  the coarse mesh was Body-only (no Hair).
