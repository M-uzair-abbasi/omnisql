"""The paper's semantic consistency selector, without PyTorch.

For each SQL query the paper samples 8 candidate questions and keeps the most "central" one: embed every
candidate (external knowledge + question) with the all-mpnet-base-v2 sentence model, compute the cosine
distance between every pair, keep the candidate with the smallest total distance to the others
(upstream question_synthesis/post_process_questions.py).

The authors load the model through sentence-transformers, which needs PyTorch (~1 GB). The same model is
published as ONNX in its own repository, so we run that with onnxruntime and do the two remaining steps
of the model's pipeline ourselves, as its config files describe them: mean pooling over the tokens, then
L2 normalisation. Same model, same vectors up to float rounding, a fraction of the install size.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = "sentence-transformers/all-mpnet-base-v2"
FILES = ("onnx/model.onnx", "tokenizer.json", "modules.json", "1_Pooling/config.json", "sentence_bert_config.json")


class MPNetEmbedder:
    def __init__(self):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        paths = {name: Path(hf_hub_download(REPO, name)) for name in FILES}  # ~440 MB once, then cached
        modules = [m["type"] for m in json.loads(paths["modules.json"].read_text())]
        pooling = json.loads(paths["1_Pooling/config.json"].read_text())
        if not pooling.get("pooling_mode_mean_tokens"):
            raise SystemExit(f"{REPO} no longer uses mean pooling; this module needs updating")
        self.normalize = any(m.endswith("Normalize") for m in modules)
        max_len = json.loads(paths["sentence_bert_config.json"].read_text())["max_seq_length"]

        self.tokenizer = Tokenizer.from_file(str(paths["tokenizer.json"]))
        self.tokenizer.enable_truncation(max_length=max_len)
        pad = "<pad>"
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id(pad), pad_token=pad)
        self.session = ort.InferenceSession(str(paths["onnx/model.onnx"]), providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}

    def encode(self, texts: list[str]) -> np.ndarray:
        enc = self.tokenizer.encode_batch(texts)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.input_names:
            feed["token_type_ids"] = np.zeros_like(ids)
        hidden = next(o for o in self.session.run(None, feed) if o.ndim == 3)  # (batch, tokens, 768)
        m = mask[..., None].astype(np.float32)
        emb = (hidden * m).sum(axis=1) / np.clip(m.sum(axis=1), 1e-9, None)
        if self.normalize:
            emb = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12, None)
        return emb


def central_index(embeddings: np.ndarray) -> int:
    """Index of the candidate with the smallest summed cosine distance to all candidates
    (scipy cdist(metric="cosine").sum(axis=1).argmin() in the authors' code)."""
    unit = embeddings / np.clip(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12, None)
    distances = 1.0 - unit @ unit.T
    return int(np.argmin(distances.sum(axis=1)))
