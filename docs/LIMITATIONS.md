# Limitations and known issues

## Direct3D-V3 1.1

- **`--texture` is not supported.** The texture stage imports CUDA-only
  `direct3d_texture_voxelization` and `nvdiffrast.torch`; neither is ported here.
  Only the geometry stage (coarse mesh + reference image → high-poly mesh) is patched.
- The patch changes local defaults in `direct3d/pipeline.py`:
  `DEFAULT_MODEL_ID = "wushuang98/Direct3D-V3"`, `DEFAULT_MAX_TOKENS = 150_000`,
  `DEFAULT_TARGET_FACES = 2_000_000`. Override with CLI flags if you need upstream defaults.
- `infer.py` passes `background_removed=True`; the reference image must already have a
  transparent background (RGBA).
- The experimental `accel/` directory from the local test machine is not included.
- The 3/4-view + hair test produced only short bob hair, not the long hair in the reference.
  The coarse mesh used was Body-only (no Hair); a coarse mesh including Hair is needed for
  long hair. The output also had 111 components and 150 non-manifold edges after welding.
- `stream_blocks` and the `DIRECT3D_V3_*` memory flags are experimental; test on your GPU.

## MIKU

- **`--offload model` OOMs on 16 GB.** Use `--offload sequential`.
- **Do not set `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`** on this ROCm stack; it
  caused `torch.AcceleratorError: CUDA error: invalid argument` during renderer `.to(cuda)`.
- `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` was needed to avoid a VAE attention OOM.
- The text-encoder release patch frees the Qwen3 text encoder after `encode_prompt`; this
  is required to keep host RAM under control on a 32 GB machine. Without it, the axe run
  peaked at 31,055 MB RAM.
- `close()` may print `skipping remove_all_hooks` with PEFT `ModulesToSaveWrapper` +
  sequential offload; this is a cleanup warning and does not affect the output.
- **Visual quality is not production-ready.** The tested kaguya run produced pale/washed-out
  albedo, low contrast, blurry details, pink patches, and a glossy look (roughness mean
  92.2/255, metallic mean 0.4/255). The upstream validator passed geometry/foreground/GLB
  integration only; it makes no material-accuracy claim.
- The output GLB from MIKU is unwelded (149,870 verts for 49,998 faces) because the input
  mesh had no normals and was exported with per-face normals. This is a mesh-export issue,
  not a ROCm issue; weld/smooth the input before UV/rigging if you need connected topology.
- Only tested on RX 9060 XT 16 GB / WSL2 / torch 2.14.0+rocm10.0.0. Other GPUs and ROCm
  versions may need different `PYTORCH_ROCM_ARCH` and header paths.

## Not included

- InfiniSplat v3 / gsplat official 3DGS rendering on ROCm (not working).
- Model weights, character assets, textures, generated meshes, or renders.
- Any commercial-use clearance for model weights or training data.
