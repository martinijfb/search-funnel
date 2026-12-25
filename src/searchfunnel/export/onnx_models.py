"""Convert the trained models to ONNX, so the server needs only ONNX Runtime.

Why: the server also needs faiss, and on macOS faiss can't share a process with torch or with
LightGBM (each brings its own OpenMP; they hang or crash). ONNX Runtime has none, and works next
to faiss. It also spares anyone running the demo the torch and LightGBM installs.

Run (two processes, for the same reason):
  uv run python -m searchfunnel.export.onnx_models encoders   # torch
  uv run python -m searchfunnel.export.onnx_models trees      # LightGBM
Writes artifacts/serve/models/: encoder.onnx, cross_encoder.onnx, their tokenizers, l1.onnx,
l2.onnx. int8 encoders were tried and dropped (see serve/models.py).
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np

from searchfunnel.paths import ARTIFACTS, CONFIGS, LTR

OUT = ARTIFACTS / "serve" / "models"
OPSET = 18
IR_VERSION = 10  # understood by every ONNX Runtime we allow


# ---- LightGBM trees -----------------------------------------------------------------------


def float32_floor(t: float) -> float:
    """Largest float32 <= t. Features are float32, so `x <= t` keeps its answer for every x."""
    with np.errstate(over="ignore"):  # LightGBM's "infinity" (1e308) becomes the float32 maximum
        f = np.float32(t)
    return float(np.nextafter(f, np.float32(-np.inf)) if float(f) > t else f)


def tree_nodes(tree: dict, tree_id: int, nodes: dict, leaves: dict) -> None:
    """Append one LightGBM tree to the attribute lists of an ONNX TreeEnsembleRegressor."""
    stack, next_id = [(tree["tree_structure"], 0)], 1
    while stack:
        n, i = stack.pop()
        split = "split_feature" in n
        left, right, missing_left, threshold, feature = 0, 0, 0, 0.0, 0
        if split:
            assert n["decision_type"] == "<=" and n["missing_type"] in ("NaN", "None")
            left, right, next_id = next_id, next_id + 1, next_id + 2
            threshold, feature = n["threshold"], n["split_feature"]
            # A feature that was never missing in training: LightGBM reads NaN as 0
            nan_left = n["default_left"] if n["missing_type"] == "NaN" else threshold >= 0
            missing_left = int(nan_left)
            stack += [(n["left_child"], left), (n["right_child"], right)]
        else:
            leaves["target_treeids"].append(tree_id)
            leaves["target_nodeids"].append(i)
            leaves["target_ids"].append(0)
            leaves["target_weights"].append(float(n["leaf_value"]))
        nodes["nodes_treeids"].append(tree_id)
        nodes["nodes_nodeids"].append(i)
        nodes["nodes_featureids"].append(feature)
        nodes["nodes_modes"].append("BRANCH_LEQ" if split else "LEAF")
        nodes["nodes_values"].append(float32_floor(threshold))
        nodes["nodes_truenodeids"].append(left)
        nodes["nodes_falsenodeids"].append(right)
        nodes["nodes_missing_value_tracks_true"].append(missing_left)


def convert_trees(booster):
    """An ONNX model: float32 [n, features] -> float32 [n, 1], features in the booster's order."""
    from onnx import TensorProto, helper

    keys = ("treeids", "nodeids", "featureids", "modes", "values", "truenodeids", "falsenodeids")
    nodes = {f"nodes_{k}": [] for k in (*keys, "missing_value_tracks_true")}
    leaves = {f"target_{k}": [] for k in ("treeids", "nodeids", "ids", "weights")}
    for i, tree in enumerate(booster.dump_model()["tree_info"]):
        tree_nodes(tree, i, nodes, leaves)
    names = booster.feature_name()
    node = helper.make_node(
        "TreeEnsembleRegressor",
        ["features"],
        ["score"],
        domain="ai.onnx.ml",
        n_targets=1,
        **nodes,
        **leaves,
    )
    graph = helper.make_graph(
        [node],
        "ranker",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, [None, len(names)])],
        [helper.make_tensor_value_info("score", TensorProto.FLOAT, [None, 1])],
    )
    opsets = [helper.make_opsetid("", OPSET), helper.make_opsetid("ai.onnx.ml", 3)]
    model = helper.make_model(graph, opset_imports=opsets)
    model.ir_version = IR_VERSION
    helper.set_model_props(model, {"features": json.dumps(names)})
    return model


def cmd_trees() -> None:
    import lightgbm as lgb
    import onnx

    l1 = json.loads((CONFIGS / "l1.json").read_text())["system"]
    l2 = json.loads((CONFIGS / "l2.json").read_text())["ranker"]
    OUT.mkdir(parents=True, exist_ok=True)
    for name, source in (("l1", l1), ("l2", f"l2_{l2}")):
        booster = lgb.Booster(model_file=LTR / f"{source}.txt")
        onnx.save(convert_trees(booster), OUT / f"{name}.onnx")
        print(f"{source} -> {name}.onnx: {booster.num_trees()} trees")


# ---- Encoders -----------------------------------------------------------------------------


def strip_debug_info(path: Path) -> None:
    """The exporter stores a stack trace per node, with this machine's file paths."""
    import onnx

    model = onnx.load(path)
    graph = model.graph
    items = [model, graph, *graph.node, *graph.value_info, *graph.input, *graph.output]
    items += graph.initializer
    for f in model.functions:
        items += [f, *f.node, *f.value_info]
    for item in items:
        item.ClearField("doc_string")
        item.ClearField("metadata_props")
    onnx.save(model, path)


def cmd_encoders() -> None:
    import torch
    from transformers import AutoModel, AutoModelForSequenceClassification

    class BiEncoder(torch.nn.Module):
        """Token ids -> L2-normalized [CLS] vector, as the sentence-transformers modules do."""

        def __init__(self, path):
            super().__init__()
            self.bert = AutoModel.from_pretrained(path, attn_implementation="eager")

        def forward(self, input_ids, attention_mask, token_type_ids):
            out = self.bert(
                input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids
            )
            return torch.nn.functional.normalize(out.last_hidden_state[:, 0], dim=-1)

    class CrossEncoder(torch.nn.Module):
        def __init__(self, path):
            super().__init__()
            self.model = AutoModelForSequenceClassification.from_pretrained(
                path, attn_implementation="eager"
            )

        def forward(self, input_ids, attention_mask, token_type_ids):
            out = self.model(
                input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids
            )
            return out.logits[:, 0]

    models = ARTIFACTS / "models"
    encoder = models / json.loads((CONFIGS / "hybrid.json").read_text())["model"]
    cross = models / json.loads((CONFIGS / "l2.json").read_text())["cross_encoder"]
    pooling = json.loads((encoder / "1_Pooling" / "config.json").read_text())
    assert "cls" in json.dumps(pooling).lower(), pooling
    OUT.mkdir(parents=True, exist_ok=True)
    names = ["input_ids", "attention_mask", "token_type_ids"]
    for name, wrapper, path in (
        ("encoder", BiEncoder, encoder),
        ("cross_encoder", CrossEncoder, cross),
    ):
        ids = torch.randint(100, 1000, (2, 16))
        inputs = (ids, torch.ones_like(ids), torch.zeros_like(ids))
        axes = {0: torch.export.Dim("batch"), 1: torch.export.Dim("tokens", max=512)}
        target = OUT / f"{name}.onnx"
        torch.onnx.export(
            wrapper(path).eval(),
            inputs,
            target,
            input_names=names,
            output_names=["output"],
            dynamic_shapes=(axes, axes, axes),
            opset_version=OPSET,
            dynamo=True,
            external_data=False,
        )
        strip_debug_info(target)
        shutil.copy(Path(path) / "tokenizer.json", OUT / f"{name}.tokenizer.json")
        print(f"{path.name} -> {name}.onnx: {target.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    {"encoders": cmd_encoders, "trees": cmd_trees}[sys.argv[1]]()
