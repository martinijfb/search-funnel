"""torch and faiss must never share a process: both bundle libomp on macOS and segfault.

Each check runs in a fresh interpreter so earlier imports in the test session don't count.
"""

import subprocess
import sys

import pytest


def loaded_after_import(module: str) -> set[str]:
    code = (
        f"import sys, {module}; print(' '.join(m for m in ('torch', 'faiss') if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return set(out.stdout.split())


@pytest.mark.parametrize(
    "module, forbidden",
    [
        ("searchfunnel.retrieval.dense", {"torch", "faiss"}),  # both lazy
        ("searchfunnel.retrieval.eval_dense", {"torch"}),  # faiss process
        ("searchfunnel.training.biencoder", {"faiss"}),  # torch process
    ],
)
def test_torch_and_faiss_stay_apart(module, forbidden):
    assert not loaded_after_import(module) & forbidden
