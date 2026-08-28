"""Quad remeshing API tests for CuMesh HIP/CUDA builds.

These tests validate the visualbruno quad reconstruct Python layer on top of the
Cardboard-box-a HIP extension. They skip on CPU-only CI runners.
"""

from __future__ import annotations

import math

import pytest
import torch

QUAD_API = (
    "reconstruct_mesh_dc_quad",
    "remesh_narrow_band_dc_quad",
    "reconstruct_mesh_dc",
    "remesh_narrow_band_dc",
)


def _subdivide_icosphere(vertices, faces):
    """One loop subdivision step."""
    import numpy as np

    edge_cache: dict[tuple[int, int], int] = {}
    verts = [vertices[i].copy() for i in range(len(vertices))]

    def midpoint(i: int, j: int) -> int:
        key = (min(i, j), max(i, j))
        if key in edge_cache:
            return edge_cache[key]
        m = (vertices[i] + vertices[j]) * 0.5
        idx = len(verts)
        verts.append(m)
        edge_cache[key] = idx
        return idx

    new_tris = []
    for i0, i1, i2 in faces:
        i0, i1, i2 = int(i0), int(i1), int(i2)
        a = midpoint(i0, i1)
        b = midpoint(i1, i2)
        c = midpoint(i2, i0)
        new_tris.extend([(i0, a, c), (i1, b, a), (i2, c, b), (a, b, c)])

    out_v = np.array(verts, dtype=np.float32)
    norms = np.linalg.norm(out_v, axis=1, keepdims=True)
    out_v = out_v / np.maximum(norms, 1e-8)
    return out_v, np.array(new_tris, dtype=np.int64)


def icosphere_tensors(device: torch.device, subdivisions: int = 2):
    """Unit icosphere as float32 GPU tensors."""
    import numpy as np

    t = (1.0 + math.sqrt(5.0)) / 2.0
    verts = np.array(
        [
            (-1, t, 0),
            (1, t, 0),
            (-1, -t, 0),
            (1, -t, 0),
            (0, -1, t),
            (0, 1, t),
            (0, -1, -t),
            (0, 1, -t),
            (t, 0, -1),
            (t, 0, 1),
            (-t, 0, -1),
            (-t, 0, 1),
        ],
        dtype=np.float32,
    )
    verts /= np.linalg.norm(verts[0])
    faces = np.array(
        [
            (0, 11, 5),
            (0, 5, 1),
            (0, 1, 7),
            (0, 7, 10),
            (0, 10, 11),
            (1, 5, 9),
            (5, 11, 4),
            (11, 10, 2),
            (10, 7, 6),
            (7, 1, 8),
            (3, 9, 4),
            (3, 4, 2),
            (3, 2, 6),
            (3, 6, 8),
            (3, 8, 9),
            (4, 9, 5),
            (2, 4, 11),
            (6, 2, 10),
            (8, 6, 7),
            (9, 8, 1),
        ],
        dtype=np.int64,
    )
    v, f = verts, faces
    for _ in range(subdivisions):
        v, f = _subdivide_icosphere(v, f)
    return (
        torch.from_numpy(v.copy()).to(device=device),
        torch.from_numpy(f.copy()).to(device=device),
    )


def test_quad_api_symbols_importable():
    pytest.importorskip("cumesh")
    import cumesh.remeshing as remeshing

    missing = [name for name in QUAD_API if not hasattr(remeshing, name)]
    assert not missing, f"missing quad API: {missing}"


@pytest.mark.gpu
def test_reconstruct_mesh_dc_quad_icosphere():
    import cumesh.remeshing as remeshing

    device = torch.device("cuda")
    vertices, faces = icosphere_tensors(device, subdivisions=2)
    assert vertices.shape[0] > 100
    assert faces.shape[0] > 100

    out_v, out_f = remeshing.reconstruct_mesh_dc_quad(
        vertices,
        faces,
        resolution=128,
        verbose=False,
        remove_inner_faces=True,
    )
    assert out_v.ndim == 2 and out_v.shape[1] == 3
    assert out_f.ndim == 2 and out_f.shape[1] == 4
    assert out_v.shape[0] > 1_000
    assert out_f.shape[0] > 1_000


@pytest.mark.gpu
def test_reconstruct_mesh_dc_icosphere():
    import cumesh.remeshing as remeshing

    device = torch.device("cuda")
    vertices, faces = icosphere_tensors(device, subdivisions=1)
    out_v, out_f = remeshing.reconstruct_mesh_dc(
        vertices,
        faces,
        resolution=64,
        verbose=False,
    )
    assert out_v.shape[0] > 100
    assert out_f.shape[0] > 100
    assert out_f.shape[1] == 3
