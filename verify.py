from __future__ import annotations

import csv
import math
import os
import random
import shutil
import tempfile
import wave
from pathlib import Path

import importlib.util
import sys

import numpy as np
import torch


TRAIN_PATH = Path(__file__).with_name("train.py")
spec = importlib.util.spec_from_file_location("train", TRAIN_PATH)
assert spec and spec.loader
mod = importlib.util.module_from_spec(spec)
sys.modules["train"] = mod
spec.loader.exec_module(mod)


ROOT = Path(tempfile.mkdtemp(prefix="grammar-verify-"))
DATA = ROOT / "data"
DATA.mkdir(parents=True, exist_ok=True)


def write_wav(path: Path, audio: np.ndarray, sr: int = 16000) -> None:
    audio = np.asarray(audio, dtype=np.float32)
    audio = np.clip(audio, -1.0, 1.0)
    int16 = (audio * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(int16.tobytes())


random.seed(0)
np.random.seed(0)
for idx, sr in enumerate([16000, 16000, 8000, 16000]):
    audio = np.sin(np.linspace(0, 40 * np.pi, sr // 2, dtype=np.float32)) * 0.1
    if idx == 2:
        audio = np.sin(np.linspace(0, 40 * np.pi, sr // 2, dtype=np.float32)) * 0.1
    write_wav(DATA / f"a{idx}.wav", audio, sr=sr)

train_csv = ROOT / "train.csv"
valid_csv = ROOT / "valid.csv"
test_csv = ROOT / "test.csv"
rows = [
    ["sample_id", "audio_path", "transcript", "score"],
    ["s0", str(DATA / "a0.wav"), "hello world", "1"],
    ["s1", str(DATA / "a1.wav"), "another sample", "2"],
    ["s2", str(DATA / "missing.wav"), "bad row", "3"],
    ["s3", str(DATA / "a2.wav"), "third sample", "4"],
]
for path in [train_csv, valid_csv, test_csv]:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerows(rows)

# Dataset / worker seeding / invalid row handling
train_ds = mod.GrammarDataset(train_csv, augment=True)
assert len(train_ds) == 4
item0 = train_ds[0]
assert item0["audio"].ndim == 1 and item0["audio"].shape[0] >= mod.MIN_AUDIO_SAMPLES
bad = train_ds[2]
assert bad["audio_ok"].item() in (False, 0)

# Parameter groups and checkpointing with a tiny mocked model.
class TinyAudio:
    config = type("cfg", (), {"num_hidden_layers": 1, "hidden_size": 4})()

    def eval(self):
        return self

    def parameters(self):
        return []

    def __call__(self, input_values, attention_mask, output_hidden_states=True, return_dict=True):
        b, t = input_values.shape
        hidden = [torch.zeros(b, 2, 4), torch.ones(b, 2, 4)]
        return type("out", (), {"hidden_states": tuple(hidden)})()

    def _get_feat_extract_output_lengths(self, lengths):
        return torch.clamp(torch.div(lengths, 320, rounding_mode="trunc"), min=1)


class TinyText:
    config = type("cfg", (), {"num_hidden_layers": 1, "hidden_size": 4})()

    def eval(self):
        return self

    def parameters(self):
        return []

    def __call__(self, **kwargs):
        ids = kwargs["input_ids"]
        b, t = ids.shape
        hidden = [torch.zeros(b, t, 4), torch.ones(b, t, 4)]
        return type("out", (), {"hidden_states": tuple(hidden)})()


orig_wav2vec = mod.Wav2Vec2Model
orig_bert = mod.BertModel
orig_auto = mod.AutoTokenizer
try:
    mod.Wav2Vec2Model = type("F", (), {"from_pretrained": staticmethod(lambda *a, **k: TinyAudio())})
    mod.BertModel = type("F", (), {"from_pretrained": staticmethod(lambda *a, **k: TinyText())})

    class DummyTok:
        def __call__(self, texts, padding=True, truncation=True, max_length=128, return_tensors="pt"):
            n = len(texts)
            return {
                "input_ids": torch.ones(n, 3, dtype=torch.long),
                "attention_mask": torch.tensor([[1, 1, 1]] * n, dtype=torch.long),
            }

    mod.AutoTokenizer = type("F", (), {"from_pretrained": staticmethod(lambda *a, **k: DummyTok())})
    model = mod.GrammarScoringModel(d_model=4)
    opt = mod.build_optimizer(model, 1e-5, 1e-3, 0.01)
    assert len(opt.param_groups) == 4
    payload = ROOT / "ckpt.pt"
    sched = mod.build_scheduler(opt, total_steps=4, warmup_ratio=0.25)
    mod.save_checkpoint(payload, model, opt, sched, 2, 0.1, mod.build_parser().parse_args([]))
    loaded, p = mod.load_checkpoint(payload)
    assert loaded.d_model == 4
finally:
    mod.Wav2Vec2Model = orig_wav2vec
    mod.BertModel = orig_bert
    mod.AutoTokenizer = orig_auto

# Dataloader and inference file ordering.
mod.Wav2Vec2Model = type("F", (), {"from_pretrained": staticmethod(lambda *a, **k: TinyAudio())})
mod.BertModel = type("F", (), {"from_pretrained": staticmethod(lambda *a, **k: TinyText())})
mod.AutoTokenizer = type("F", (), {"from_pretrained": staticmethod(lambda *a, **k: DummyTok())})
model = mod.GrammarScoringModel(d_model=4)
ckpt = ROOT / "ckpt2.pt"
mod.save_checkpoint(ckpt, model, mod.build_optimizer(model, 1e-5, 1e-3, 0.01), mod.build_scheduler(mod.build_optimizer(model, 1e-5, 1e-3, 0.01), 2, 0.5), 1, 0.0, mod.build_parser().parse_args([]))
args = mod.build_parser().parse_args([
    "--test_csv", str(test_csv),
    "--checkpoint", str(ckpt),
    "--output_csv", str(ROOT / "preds.csv"),
    "--batch_size", "2",
    "--num_workers", "0",
])
mod.run_inference(args)
with (ROOT / "preds.csv").open() as f:
    rows_out = list(csv.DictReader(f))
assert [r["sample_id"] for r in rows_out] == ["s0", "s1", "s2", "s3"]
assert rows_out[0]["pred_score"]
print("VERIFY_OK")
print(ROOT)
