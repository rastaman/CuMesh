## Summary

Adds the **quad dual-contouring remesh API** to the HIP/ROCm CuMesh port by
syncing `cumesh/remeshing.py` from [visualbruno/CuMesh](https://github.com/visualbruno/CuMesh) @ `d10e54c`.

[ComfyUI-Trellis2](https://github.com/visualbruno/ComfyUI-Trellis2) calls
`CuMesh.remeshing.reconstruct_mesh_dc_quad` (`Trellis2ReconstructMeshWithQuad`).
The Cardboard-box-a HIP fork (@ `2ef5f9d`) exposes the **same** C extension entry
points as upstream (`src/remesh/api.h` is byte-identical); only the Python layer
lagged behind.

**No new HIP/CUDA kernels** — pure Python overlay validated on gfx1150 (Radeon 890M).

## Why not port new C++ kernels?

visualbruno's quad functions are implemented in Python using existing bindings:
`_C.simple_dual_contour`, hashmap helpers, and `cuBVH.signed_distance(mode="raystab")`.
All are already present in this fork.

## Tests

- `tests/test_quad_remeshing.py` — API presence + icosphere GPU integration
- Skips automatically when `torch.cuda.is_available()` is false (CI without AMD GPU)
- Run: `pip install -e ".[test]" && pytest tests/ -v`

Validated on: AMD Radeon 890M, ROCm 7.2, `PYTORCH_ROCM_ARCH=gfx1150`, native gfx1150
(no `HSA_OVERRIDE_GFX_VERSION`).

## Provenance / assistance

See `ATTRIBUTION.md` in the Expansible contribution bundle (human + AI-assisted
bring-up; production-tested on homelab hardware).

## Related

- visualbruno/ComfyUI-Trellis2#185 (ROCm discussion)
- Expansible `comfyui-games-setup` TRELLIS.2 ROCm experiment docs
