"""torch and faiss must never share a process: both bundle libomp on macOS and segfault.

LightGBM loads a third copy (Homebrew's), so it stays out of the faiss processes too.
Each check runs in a fresh interpreter so earlier imports in the test session don't count.
"""

import subprocess
import sys

import pytest


def loaded_after_import(module: str) -> set[str]:
    code = f"import sys, {module}; print(*({{'torch', 'faiss', 'lightgbm'}} & set(sys.modules)))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return set(out.stdout.split())


@pytest.mark.parametrize(
    "module, forbidden",
    [
        ("searchfunnel.retrieval.dense", {"torch", "faiss"}),  # both lazy
        ("searchfunnel.retrieval.eval_dense", {"torch"}),  # faiss process
        ("searchfunnel.training.biencoder", {"faiss"}),  # torch process
        ("searchfunnel.retrieval.candidates", {"torch", "lightgbm"}),  # faiss process
        ("searchfunnel.training.leakage_check", {"faiss", "lightgbm"}),
        ("searchfunnel.features.build", {"torch", "faiss", "lightgbm"}),
        ("searchfunnel.ranking.ablate", {"torch", "faiss"}),  # imports every ranking module
        ("searchfunnel.ranking.l1_lists", {"torch", "faiss"}),
        ("searchfunnel.ranking.eval_l2", {"torch", "faiss"}),  # reads saved cross-encoder scores
        ("searchfunnel.ranking.cross_encoder", {"faiss", "lightgbm"}),
        ("searchfunnel.training.cross_encoder", {"faiss", "lightgbm"}),
        ("searchfunnel.retrieval.run_dense", {"torch", "lightgbm"}),
        ("searchfunnel.retrieval.openai_compare", {"torch", "faiss", "lightgbm"}),
        ("searchfunnel.ranking.run_ltr", {"torch", "faiss"}),
        ("searchfunnel.serve.engine", {"torch", "lightgbm"}),  # faiss + ONNX Runtime
        ("searchfunnel.serve.app", {"torch", "lightgbm"}),
        ("searchfunnel.export.onnx_models", {"faiss"}),
        ("searchfunnel.export.demo_catalog", {"faiss", "torch", "lightgbm"}),
        ("searchfunnel.export.site_data", {"faiss", "torch", "lightgbm"}),
        ("searchfunnel.eval.final", {"torch", "faiss", "lightgbm"}),
        ("searchfunnel.eval.latency", {"torch", "faiss", "lightgbm"}),  # each command loads one
        ("searchfunnel.features.extract", {"torch", "faiss", "lightgbm"}),  # used by all
    ],
)
def test_torch_and_faiss_stay_apart(module, forbidden):
    assert not loaded_after_import(module) & forbidden
