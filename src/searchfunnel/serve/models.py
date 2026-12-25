"""The trained models as the server runs them: ONNX Runtime on the CPU, no torch, no LightGBM.

Built by export/onnx_models.py. Inputs and truncation match how the models were trained.
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge's
ENCODER_TOKENS, PAIR_TOKENS = 128, 192
INPUTS = ("input_ids", "attention_mask", "token_type_ids")


def session(path: Path, threads: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads  # 0 = one per physical core
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class TextModel:
    def __init__(self, folder: Path, name: str, max_tokens: int, threads: int):
        self.session = session(folder / f"{name}.onnx", threads)
        self.tokenizer = Tokenizer.from_file(str(folder / f"{name}.tokenizer.json"))
        self.tokenizer.enable_truncation(max_tokens, strategy="longest_first")
        self.tokenizer.no_padding()

    def run(self, batch: list) -> np.ndarray:
        """`batch` holds tokenized texts; they are padded to the longest one."""
        shape = (len(batch), max(len(e.ids) for e in batch))
        ids, mask, types = (np.zeros(shape, dtype=np.int64) for _ in INPUTS)
        for i, e in enumerate(batch):
            n = len(e.ids)
            ids[i, :n], mask[i, :n], types[i, :n] = e.ids, 1, e.type_ids
        return self.session.run(None, dict(zip(INPUTS, (ids, mask, types), strict=True)))[0]


class QueryEncoder(TextModel):
    def __init__(self, folder: Path):
        super().__init__(folder, "encoder", ENCODER_TOKENS, threads=0)

    def encode(self, query: str) -> np.ndarray:
        return self.run([self.tokenizer.encode(QUERY_PREFIX + query)])[0]


class CrossEncoder(TextModel):
    """Scores (query, product) pairs in many tiny batches of similar length, one thread each.

    On an M4 Pro this took 30 ms for 25 products, against 62 ms as one batch on 10 threads. An int8
    version was no faster there and changed the ranking, so the models stay in float32.
    """

    BATCH = 2

    def __init__(self, folder: Path):
        super().__init__(folder, "cross_encoder", PAIR_TOKENS, threads=1)
        self.pool = ThreadPoolExecutor(min(10, os.cpu_count() or 1))

    def score(self, query: str, docs: list[str]) -> np.ndarray:
        pairs = self.tokenizer.encode_batch([(query, d) for d in docs])
        order = np.argsort([len(p.ids) for p in pairs])
        parts = [order[i : i + self.BATCH] for i in range(0, len(order), self.BATCH)]
        scores = np.empty(len(docs), dtype=np.float32)
        for part, s in zip(
            parts, self.pool.map(lambda ix: self.run([pairs[i] for i in ix]), parts), strict=True
        ):
            scores[part] = s
        return scores


class Trees:
    """A LightGBM ranker. `features` is the column order it expects."""

    def __init__(self, folder: Path, name: str, threads: int = 1):
        self.session = session(folder / f"{name}.onnx", threads)
        meta = self.session.get_modelmeta().custom_metadata_map
        self.features: list[str] = json.loads(meta["features"])

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert X.shape[1] == len(self.features)
        return self.session.run(None, {"features": X.astype(np.float32)})[0][:, 0]
