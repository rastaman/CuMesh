"""Pytest configuration for CuMesh quad remeshing tests."""

from __future__ import annotations

import pytest
import torch


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "gpu: requires torch.cuda (ROCm or CUDA) and an installed cumesh HIP/CUDA build",
    )


def _gpu_available() -> bool:
    try:
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def pytest_collection_modifyitems(config, items):
    skip_gpu = pytest.mark.skip(
        reason="requires torch.cuda and a built cumesh extension (ROCm/CUDA GPU)",
    )
    for item in items:
        if "gpu" in item.keywords and not _gpu_available():
            item.add_marker(skip_gpu)
