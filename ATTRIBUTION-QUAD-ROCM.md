# Attribution

This contribution was prepared by **Rastaman** (Expansible / iWars homelab) with
substantial assistance from **AI coding agents** (Claude via Cursor and related
tools). The human owner validated every change on real hardware: AMD Radeon 890M
(gfx1150), ROCm 7.2, PyTorch 2.12+rocm.

The **quad remeshing Python** (`cumesh/remeshing.py`) is not original work in this
PR. It is synchronized from [visualbruno/CuMesh](https://github.com/visualbruno/CuMesh)
commit `d10e54c30ddd03d11472c1431693f985501c7966`, which implements
`reconstruct_mesh_dc_quad` and related helpers in pure Python on top of the existing
CuMesh C++/HIP extension API.

The **integration insight** (overlay `remeshing.py` only on the Cardboard-box-a HIP
port; do not replace `cumesh.py` / `xatlas.py`) and the **tests** were developed
during the TRELLIS.2-on-ROCm bring-up documented in the Expansible `comfyui-games-setup`
repository (`docs/TRELLIS2_CUMESH_PORT_HANDOFF.md`, `docs/TRELLIS2_ROCM_EXPERIMENT.md`).

Production validation: textured GLB end-to-end on gfx1150, ComfyUI-Trellis2
`Trellis2ReconstructMeshWithQuad` node, 2026-07-09.
