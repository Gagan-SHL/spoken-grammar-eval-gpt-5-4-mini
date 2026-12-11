from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, Dataset

try:
    from transformers import AutoTokenizer, BertModel, Wav2Vec2Model
except Exception as exc:  # pragma: no cover - import is exercised in runtime envs
    AutoTokenizer = None  # type: ignore[assignment]
    BertModel = None  # type: ignore[assignment]
    Wav2Vec2Model = None  # type: ignore[assignment]
    TRANSFORMERS_IMPORT_ERROR = exc
else:
    TRANSFORMERS_IMPORT_ERROR = None

TARGET_SAMPLE_RATE = 16000
MIN_AUDIO_SAMPLES = 400
DEFAULT_AUDIO_MODEL = "facebook/wav2vec2-base-960h"
DEFAULT_TEXT_MODEL = "bert-base-uncased"
DEFAULT_D_MODEL = 256
DEFAULT_MAX_AUDIO_SEC = 60.0
DEFAULT_MAX_TEXT_LEN = 128


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed % (2**32 - 1))
    torch.manual_seed(worker_seed)


def is_number(value: str) -> bool:
    try:
        float(value)
        return True
    except Exception:
        return False


def _safe_float(value: str | None) -> Optional[float]:
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    try:
        return float(value)
    except Exception:
        return None


@dataclass
class SampleRecord:
    sample_id: str
    audio_path: str
    transcript: str
    score: Optional[float]
    row_index: int


@dataclass
class Batch:
    sample_ids: List[str]
    audio_inputs: torch.Tensor
    audio_attention_mask: torch.Tensor
    text_inputs: Dict[str, torch.Tensor]
    labels: torch.Tensor
    audio_ok: torch.Tensor
    row_indices: torch.Tensor


class GrammarDataset(Dataset):
    """Read wavs on demand, keep invalid rows, and mark them for masking."""

    def __init__(
        self,
        csv_path: str | Path,
        *,
        max_audio_sec: float = DEFAULT_MAX_AUDIO_SEC,
        target_sample_rate: int = TARGET_SAMPLE_RATE,
        augment: bool = False,
        id_col: Optional[str] = None,
        audio_col: Optional[str] = None,
        text_col: Optional[str] = None,
        score_col: Optional[str] = None,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.base_dir = self.csv_path.parent
        self.max_audio_sec = float(max_audio_sec)
        self.target_sample_rate = int(target_sample_rate)
        self.augment = bool(augment)
        self.id_col = id_col
        self.audio_col = audio_col
        self.text_col = text_col
        self.score_col = score_col
        self.records = self._load_records(self.csv_path)

    @staticmethod
    def _detect_columns(headers: Sequence[str]) -> Dict[str, int]:
        lowered = {h.strip().lower(): i for i, h in enumerate(headers)}

        def pick(*candidates: str) -> Optional[int]:
            for c in candidates:
                if c in lowered:
                    return lowered[c]
            return None

        return {
            "id": pick("sample_id", "id", "uid", "row_id", "sample", "example_id"),
            "audio": pick("audio_path", "wav_path", "path", "file_path", "filename", "audio"),
            "text": pick("transcript", "text", "utterance", "sentence", "prompt", "asr"),
            "score": pick("score", "label", "target", "grammar_score", "y"),
        }

    def _load_records(self, path: Path) -> List[SampleRecord]:
        rows: List[List[str]] = []
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            rows = [row for row in reader if row and any(cell.strip() for cell in row)]
        if not rows:
            return []

        has_header = any(not is_number(cell) for cell in rows[0])
        records: List[SampleRecord] = []
        if has_header:
            headers = [c.strip() for c in rows[0]]
            cols = self._detect_columns(headers)
            if self.id_col is not None and self.id_col in headers:
                cols["id"] = headers.index(self.id_col)
            if self.audio_col is not None and self.audio_col in headers:
                cols["audio"] = headers.index(self.audio_col)
            if self.text_col is not None and self.text_col in headers:
                cols["text"] = headers.index(self.text_col)
            if self.score_col is not None and self.score_col in headers:
                cols["score"] = headers.index(self.score_col)
            for idx, row in enumerate(rows[1:]):
                records.append(self._row_to_record(row, idx, cols))
        else:
            for idx, row in enumerate(rows):
                records.append(
                    SampleRecord(
                        sample_id=row[0].strip() if len(row) > 0 and row[0].strip() else f"row_{idx}",
                        audio_path=row[1].strip() if len(row) > 1 else "",
                        transcript=row[2].strip() if len(row) > 2 else "",
                        score=_safe_float(row[3] if len(row) > 3 else None),
                        row_index=idx,
                    )
                )
        return records

    def _row_to_record(self, row: Sequence[str], idx: int, cols: Dict[str, Optional[int]]) -> SampleRecord:
        def get(col: Optional[int], fallback: str = "") -> str:
            if col is None or col >= len(row):
                return fallback
            return row[col].strip()

        sample_id = get(cols["id"], f"row_{idx}")
        audio_path = get(cols["audio"])
        transcript = get(cols["text"])
        score = _safe_float(get(cols["score"], ""))
        return SampleRecord(sample_id=sample_id or f"row_{idx}", audio_path=audio_path, transcript=transcript, score=score, row_index=idx)

    def __len__(self) -> int:
        return len(self.records)

    def _read_wav(self, wav_path: Path) -> Tuple[np.ndarray, int]:
        if not wav_path.exists():
            raise FileNotFoundError(str(wav_path))
        with wave.open(str(wav_path), "rb") as wf:
            channels = wf.getnchannels()
            sr = wf.getframerate()
            sampwidth = wf.getsampwidth()
            max_frames = int(self.max_audio_sec * sr) if self.max_audio_sec > 0 else wf.getnframes()
            frames = wf.readframes(min(wf.getnframes(), max_frames))
        if sampwidth == 1:
            audio = np.frombuffer(frames, dtype=np.uint8).astype(np.float32)
            audio = (audio - 128.0) / 128.0
        elif sampwidth == 2:
            audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        elif sampwidth == 3:
            raw = np.frombuffer(frames, dtype=np.uint8)
            if raw.size % 3:
                raw = raw[: raw.size - raw.size % 3]
            raw = raw.reshape(-1, 3)
            signed = (raw[:, 0].astype(np.int32) | (raw[:, 1].astype(np.int32) << 8) | (raw[:, 2].astype(np.int32) << 16))
            signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
            audio = signed.astype(np.float32) / 8388608.0
        elif sampwidth == 4:
            audio = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"unsupported wav sample width: {sampwidth}")
        if channels > 1:
            audio = audio.reshape(-1, channels).mean(axis=1)
        return audio.astype(np.float32), sr

    def _resample_audio(self, audio: np.ndarray, sr: int) -> Tuple[np.ndarray, int]:
        if sr == self.target_sample_rate or not audio.size:
            return audio.astype(np.float32), sr
        x_old = np.linspace(0.0, 1.0, num=audio.shape[0], endpoint=True)
        x_new = np.linspace(0.0, 1.0, num=max(1, int(round(audio.shape[0] * self.target_sample_rate / sr))), endpoint=True)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)
        return audio, self.target_sample_rate

    def _augment_audio(self, audio: np.ndarray) -> np.ndarray:
        gain_db = random.uniform(-6.0, 6.0)
        audio = audio * float(10.0 ** (gain_db / 20.0))
        snr_db = random.uniform(15.0, 30.0)
        sig_rms = float(np.sqrt(np.mean(audio**2) + 1e-12))
        noise_rms = sig_rms / float(10.0 ** (snr_db / 20.0))
        noise = np.random.normal(0.0, max(noise_rms, 1e-12), size=audio.shape).astype(np.float32)
        return np.clip(audio + noise, -1.0, 1.0).astype(np.float32)

    def __getitem__(self, index: int) -> Dict[str, object]:
        rec = self.records[index]
        audio_ok = True
        audio = np.zeros(MIN_AUDIO_SAMPLES, dtype=np.float32)
        try:
            audio_path = Path(rec.audio_path)
            if not audio_path.is_absolute():
                audio_path = self.base_dir / audio_path
            wav, sr = self._read_wav(audio_path)
            audio = wav
            if self.augment:
                audio = self._augment_audio(audio)
            audio, sr = self._resample_audio(audio, sr)
            if sr != self.target_sample_rate:
                raise ValueError(f"unexpected sample rate: {sr}")
        except Exception:
            audio_ok = False
            audio = np.zeros(MIN_AUDIO_SAMPLES, dtype=np.float32)
        if audio.shape[0] < MIN_AUDIO_SAMPLES:
            audio = np.pad(audio, (0, MIN_AUDIO_SAMPLES - audio.shape[0]))
        return {
            "sample_id": rec.sample_id,
            "audio": torch.from_numpy(audio.copy()),
            "transcript": rec.transcript or "",
            "score": torch.tensor(float("nan") if rec.score is None else float(rec.score), dtype=torch.float32),
            "audio_ok": torch.tensor(audio_ok, dtype=torch.bool),
            "row_index": torch.tensor(rec.row_index, dtype=torch.long),
        }


class GrammarCollator:
    def __init__(self, tokenizer_name: str, max_text_len: int = DEFAULT_MAX_TEXT_LEN) -> None:
        self.tokenizer_name = tokenizer_name
        self.max_text_len = max_text_len
        self._tokenizer = None

    def _get_tokenizer(self):
        if self._tokenizer is None:
            if AutoTokenizer is None:
                raise RuntimeError(f"transformers is unavailable: {TRANSFORMERS_IMPORT_ERROR}")
            self._tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name, use_fast=True)
        return self._tokenizer

    def __call__(self, batch: Sequence[Dict[str, object]]) -> Batch:
        tokenizer = self._get_tokenizer()
        sample_ids = [str(item["sample_id"]) for item in batch]
        audio_items = [item["audio"] for item in batch]
        audio_lens = [int(x.shape[0]) for x in audio_items]  # type: ignore[attr-defined]
        max_audio_len = max(max(audio_lens), MIN_AUDIO_SAMPLES)
        audio_inputs = torch.zeros(len(batch), max_audio_len, dtype=torch.float32)
        audio_attention_mask = torch.zeros(len(batch), max_audio_len, dtype=torch.long)
        for i, audio in enumerate(audio_items):
            audio = audio.float()  # type: ignore[assignment]
            length = min(audio.shape[0], max_audio_len)
            audio_inputs[i, :length] = audio[:length]
            audio_attention_mask[i, :length] = 1
        text_inputs = tokenizer(
            [str(item["transcript"]) for item in batch],
            padding=True,
            truncation=True,
            max_length=self.max_text_len,
            return_tensors="pt",
        )
        labels = torch.stack([item["score"] for item in batch]).float()  # type: ignore[list-item]
        audio_ok = torch.stack([item["audio_ok"] for item in batch]).bool()  # type: ignore[list-item]
        row_indices = torch.stack([item["row_index"] for item in batch]).long()  # type: ignore[list-item]
        return Batch(
            sample_ids=sample_ids,
            audio_inputs=audio_inputs,
            audio_attention_mask=audio_attention_mask,
            text_inputs={k: v for k, v in text_inputs.items()},
            labels=labels,
            audio_ok=audio_ok,
            row_indices=row_indices,
        )


class GrammarScoringModel(nn.Module):
    def __init__(
        self,
        *,
        audio_model_name: str = DEFAULT_AUDIO_MODEL,
        text_model_name: str = DEFAULT_TEXT_MODEL,
        d_model: int = DEFAULT_D_MODEL,
    ) -> None:
        super().__init__()
        if Wav2Vec2Model is None or BertModel is None:
            raise RuntimeError(f"transformers is unavailable: {TRANSFORMERS_IMPORT_ERROR}")
        self.audio_model_name = audio_model_name
        self.text_model_name = text_model_name
        self.d_model = d_model
        self.audio_encoder = Wav2Vec2Model.from_pretrained(audio_model_name)
        self.text_encoder = BertModel.from_pretrained(text_model_name, add_pooling_layer=False)
        self.audio_encoder.config.output_hidden_states = True
        self.text_encoder.config.output_hidden_states = True
        for module in (self.audio_encoder, self.text_encoder):
            for p in module.parameters():
                p.requires_grad = False
            module.eval()
        self.audio_layer_weights = nn.Parameter(torch.zeros(self.audio_encoder.config.num_hidden_layers + 1))
        self.text_layer_weights = nn.Parameter(torch.zeros(self.text_encoder.config.num_hidden_layers + 1))
        self.audio_seq_proj = nn.Linear(self.audio_encoder.config.hidden_size, d_model)
        self.audio_transformer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, batch_first=True)
        self.audio_attn_pool = nn.Linear(d_model, 1)
        self.text_proj = nn.Linear(self.text_encoder.config.hidden_size, d_model)
        self.text_gru = nn.GRU(
            input_size=d_model,
            hidden_size=max(1, d_model // 2),
            batch_first=True,
            bidirectional=True,
        )
        self.text_seq_proj = nn.Linear(max(1, d_model // 2) * 2, d_model)
        self.text_pool_proj = nn.Linear(d_model * 2, d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True)
        self.cross_ln = nn.LayerNorm(d_model)
        self.fusion_gate = nn.Linear(d_model * 3, d_model * 3)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(d_model, 1),
        )

    def train(self, mode: bool = True):  # keep frozen encoders in eval mode
        super().train(mode)
        self.audio_encoder.eval()
        self.text_encoder.eval()
        return self

    @staticmethod
    def _mix_hidden_states(hidden_states: Sequence[torch.Tensor], layer_weights: torch.Tensor) -> torch.Tensor:
        stacked = torch.stack(list(hidden_states), dim=0)
        weights = torch.softmax(layer_weights, dim=0).view(-1, 1, 1, 1)
        return (weights * stacked).sum(dim=0)

    @staticmethod
    def _lengths_to_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
        return torch.arange(max_len, device=lengths.device).unsqueeze(0) < lengths.unsqueeze(1)

    def forward(
        self,
        audio_inputs: torch.Tensor,
        audio_attention_mask: torch.Tensor,
        text_inputs: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        with torch.no_grad():
            audio_outputs = self.audio_encoder(
                input_values=audio_inputs,
                attention_mask=audio_attention_mask,
                output_hidden_states=True,
                return_dict=True,
            )
        audio_hidden = self._mix_hidden_states(audio_outputs.hidden_states, self.audio_layer_weights)
        audio_seq = self.audio_seq_proj(audio_hidden)
        frame_lengths = self.audio_encoder._get_feat_extract_output_lengths(audio_attention_mask.sum(dim=1).long())
        frame_lengths = frame_lengths.clamp(min=1)
        audio_mask = self._lengths_to_mask(frame_lengths, audio_seq.size(1))
        audio_seq = self.audio_transformer(audio_seq, src_key_padding_mask=~audio_mask)
        audio_scores = self.audio_attn_pool(audio_seq).squeeze(-1)
        audio_scores = audio_scores.masked_fill(~audio_mask, -1e9)
        audio_weights = torch.softmax(audio_scores, dim=-1)
        audio_vec = torch.bmm(audio_weights.unsqueeze(1), audio_seq).squeeze(1)

        with torch.no_grad():
            text_outputs = self.text_encoder(**text_inputs, output_hidden_states=True, return_dict=True)
        text_hidden = self._mix_hidden_states(text_outputs.hidden_states, self.text_layer_weights)
        text_hidden = self.text_proj(text_hidden)
        text_lengths = text_inputs["attention_mask"].sum(dim=1).long().clamp(min=1)
        packed = pack_padded_sequence(text_hidden, text_lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, _ = self.text_gru(packed)
        text_seq, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=text_hidden.size(1))
        text_seq = self.text_seq_proj(text_seq)
        text_mask = text_inputs["attention_mask"].bool()
        text_mean = (text_seq * text_mask.unsqueeze(-1)).sum(dim=1) / text_lengths.unsqueeze(-1).float()
        text_max = text_seq.masked_fill(~text_mask.unsqueeze(-1), float("-inf")).amax(dim=1)
        text_max = torch.where(torch.isfinite(text_max), text_max, text_mean)
        text_vec = self.text_pool_proj(torch.cat([text_mean, text_max], dim=-1))

        cross_out, _ = self.cross_attn(query=text_seq, key=audio_seq, value=audio_seq, key_padding_mask=~audio_mask, need_weights=False)
        cross_seq = self.cross_ln(text_seq + cross_out)
        cross_vec = (cross_seq * text_mask.unsqueeze(-1)).sum(dim=1) / text_lengths.unsqueeze(-1).float()

        fused_sources = torch.stack([audio_vec, text_vec, cross_vec], dim=1)
        gate_logits = self.fusion_gate(torch.cat([audio_vec, text_vec, cross_vec], dim=-1)).view(-1, 3, self.d_model)
        gate_weights = torch.softmax(gate_logits, dim=1)
        fused = (gate_weights * fused_sources).sum(dim=1)
        raw_score = self.head(fused).squeeze(-1)
        score = 1.0 + 4.0 * torch.sigmoid(raw_score)
        return score, {
            "audio_vec": audio_vec,
            "text_vec": text_vec,
            "cross_vec": cross_vec,
            "fused": fused,
        }


def _group_params(model: nn.Module):
    seq_decay, seq_nodecay, head_decay, head_nodecay = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_head = name.startswith(("audio_layer_weights", "text_layer_weights", "fusion_gate", "head"))
        no_decay = name.endswith("bias") or ".bias" in name or "norm" in name.lower() or "layer_weights" in name
        if is_head:
            (head_nodecay if no_decay else head_decay).append(p)
        else:
            (seq_nodecay if no_decay else seq_decay).append(p)
    return seq_decay, seq_nodecay, head_decay, head_nodecay


def build_optimizer(model: nn.Module, lr_seq: float, lr_head: float, weight_decay: float) -> torch.optim.Optimizer:
    seq_decay, seq_nodecay, head_decay, head_nodecay = _group_params(model)
    param_groups = [
        {"params": seq_decay, "lr": lr_seq, "weight_decay": weight_decay, "name": "sequence_decay"},
        {"params": seq_nodecay, "lr": lr_seq, "weight_decay": 0.0, "name": "sequence_nodecay"},
        {"params": head_decay, "lr": lr_head, "weight_decay": weight_decay, "name": "head_decay"},
        {"params": head_nodecay, "lr": lr_head, "weight_decay": 0.0, "name": "head_nodecay"},
    ]
    return torch.optim.AdamW(param_groups)


def print_model_summary(model: nn.Module, optimizer: torch.optim.Optimizer) -> None:
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"frozen_params={frozen}")
    print(f"trainable_params={trainable}")
    for i, group in enumerate(optimizer.param_groups):
        print(f"param_group_{i}: name={group.get('name')} lr={group['lr']} weight_decay={group['weight_decay']} params={len(group['params'])}")


def cosine_warmup_lambda(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.0) -> float:
    if total_steps <= 0:
        return 1.0
    if step < warmup_steps:
        return max(0.0, float(step + 1) / max(1, warmup_steps))
    progress = min(1.0, float(step - warmup_steps) / max(1, total_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine


def build_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_ratio: float):
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: cosine_warmup_lambda(step, total_steps, warmup_steps))


def pearson_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size < 2:
        return 0.0
    if np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
        return 0.0
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


@torch.no_grad()
def evaluate(model: GrammarScoringModel, loader: DataLoader, l1_weight: float, mse_weight: float, device: torch.device) -> Dict[str, float]:
    model.eval()
    total_l1 = total_mse = total_loss = 0.0
    total_count = 0
    preds: List[float] = []
    trues: List[float] = []
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        scores, _ = model(batch.audio_inputs, batch.audio_attention_mask, batch.text_inputs)
        valid = torch.isfinite(batch.labels)
        if not valid.any():
            continue
        pred = scores[valid]
        true = batch.labels[valid]
        l1 = torch.nn.functional.l1_loss(pred, true, reduction="mean")
        mse = torch.nn.functional.mse_loss(pred, true, reduction="mean")
        loss = l1_weight * l1 + mse_weight * mse
        n = int(valid.sum().item())
        total_l1 += float(l1.item()) * n
        total_mse += float(mse.item()) * n
        total_loss += float(loss.item()) * n
        total_count += n
        preds.extend(pred.detach().cpu().tolist())
        trues.extend(true.detach().cpu().tolist())
    y_true = np.asarray(trues, dtype=np.float32)
    y_pred = np.asarray(preds, dtype=np.float32)
    return {
        "loss": total_loss / max(1, total_count),
        "l1": total_l1 / max(1, total_count),
        "mse": total_mse / max(1, total_count),
        "pearson": pearson_corr(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "count": float(total_count),
    }


def move_batch_to_device(batch: Batch, device: torch.device) -> Batch:
    return Batch(
        sample_ids=batch.sample_ids,
        audio_inputs=batch.audio_inputs.to(device),
        audio_attention_mask=batch.audio_attention_mask.to(device),
        text_inputs={k: v.to(device) for k, v in batch.text_inputs.items()},
        labels=batch.labels.to(device),
        audio_ok=batch.audio_ok.to(device),
        row_indices=batch.row_indices.to(device),
    )


def train_one_epoch(
    model: GrammarScoringModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    l1_weight: float,
    mse_weight: float,
    device: torch.device,
    max_grad_norm: float,
) -> Dict[str, float]:
    model.train(True)
    total_l1 = total_mse = total_loss = 0.0
    total_count = 0
    grad_norms: List[float] = []
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        scores, _ = model(batch.audio_inputs, batch.audio_attention_mask, batch.text_inputs)
        valid = torch.isfinite(batch.labels)
        if not valid.any():
            continue
        pred = scores[valid]
        true = batch.labels[valid]
        l1 = torch.nn.functional.l1_loss(pred, true, reduction="mean")
        mse = torch.nn.functional.mse_loss(pred, true, reduction="mean")
        loss = l1_weight * l1 + mse_weight * mse
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm).item())
        optimizer.step()
        scheduler.step()
        n = int(valid.sum().item())
        total_l1 += float(l1.item()) * n
        total_mse += float(mse.item()) * n
        total_loss += float(loss.item()) * n
        total_count += n
        grad_norms.append(grad_norm)
    return {
        "loss": total_loss / max(1, total_count),
        "l1": total_l1 / max(1, total_count),
        "mse": total_mse / max(1, total_count),
        "grad_norm": float(np.mean(grad_norms)) if grad_norms else 0.0,
        "count": float(total_count),
    }


def save_checkpoint(path: str | Path, model: GrammarScoringModel, optimizer, scheduler, epoch: int, best_metric: float, args: argparse.Namespace) -> None:
    path = Path(path)
    payload = {
        "model_state_dict": model.state_dict(),
        "model_kwargs": {
            "audio_model_name": model.audio_model_name,
            "text_model_name": model.text_model_name,
            "d_model": model.d_model,
        },
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "epoch": epoch,
        "best_metric": best_metric,
        "args": vars(args),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> Tuple[GrammarScoringModel, Dict[str, object]]:
    payload = torch.load(path, map_location=map_location)
    model = GrammarScoringModel(**payload["model_kwargs"])
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, payload


def make_dataloader(
    csv_path: str | Path,
    *,
    tokenizer_name: str,
    max_audio_sec: float,
    max_text_len: int,
    batch_size: int,
    shuffle: bool,
    augment: bool,
    num_workers: int,
    seed: int,
    id_col: Optional[str] = None,
    audio_col: Optional[str] = None,
    text_col: Optional[str] = None,
    score_col: Optional[str] = None,
) -> DataLoader:
    dataset = GrammarDataset(
        csv_path,
        max_audio_sec=max_audio_sec,
        augment=augment,
        id_col=id_col,
        audio_col=audio_col,
        text_col=text_col,
        score_col=score_col,
    )
    collator = GrammarCollator(tokenizer_name=tokenizer_name, max_text_len=max_text_len)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collator,
        worker_init_fn=seed_worker,
        generator=generator,
        persistent_workers=num_workers > 0,
        drop_last=False,
    )


def run_training(args: argparse.Namespace) -> None:
    device = torch.device("cpu")
    set_seed(args.seed)
    train_loader = make_dataloader(
        args.train_csv,
        tokenizer_name=args.text_model,
        max_audio_sec=args.max_audio_sec,
        max_text_len=args.max_text_len,
        batch_size=args.batch_size,
        shuffle=True,
        augment=True,
        num_workers=args.num_workers,
        seed=args.seed,
        id_col=args.id_col,
        audio_col=args.audio_col,
        text_col=args.text_col,
        score_col=args.score_col,
    )
    if args.valid_csv:
        valid_loader = make_dataloader(
            args.valid_csv,
            tokenizer_name=args.text_model,
            max_audio_sec=args.max_audio_sec,
            max_text_len=args.max_text_len,
            batch_size=args.eval_batch_size,
            shuffle=False,
            augment=False,
            num_workers=args.num_workers,
            seed=args.seed + 1,
            id_col=args.id_col,
            audio_col=args.audio_col,
            text_col=args.text_col,
            score_col=args.score_col,
        )
    else:
        valid_loader = None
    model = GrammarScoringModel(audio_model_name=args.audio_model, text_model_name=args.text_model, d_model=args.d_model).to(device)
    optimizer = build_optimizer(model, lr_seq=args.lr_seq, lr_head=args.lr_head, weight_decay=args.weight_decay)
    total_steps = max(1, len(train_loader) * args.epochs)
    scheduler = build_scheduler(optimizer, total_steps=total_steps, warmup_ratio=args.warmup_ratio)
    print_model_summary(model, optimizer)
    best_metric = -float("inf")
    for epoch in range(1, args.epochs + 1):
        train_stats = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            args.l1_weight,
            args.mse_weight,
            device,
            args.max_grad_norm,
        )
        if valid_loader is None:
            val_stats = {"loss": float("nan"), "l1": float("nan"), "mse": float("nan"), "pearson": float("nan"), "rmse": float("nan")}
        else:
            val_stats = evaluate(model, valid_loader, args.l1_weight, args.mse_weight, device)
        print(
            f"epoch {epoch} | "
            f"train_total={train_stats['loss']:.4f} train_l1={train_stats['l1']:.4f} train_mse={train_stats['mse']:.4f} "
            f"grad_norm={train_stats['grad_norm']:.4f} | "
            f"val_total={val_stats['loss']:.4f} val_l1={val_stats['l1']:.4f} val_mse={val_stats['mse']:.4f} "
            f"val_pearson={val_stats['pearson']:.4f} val_rmse={val_stats['rmse']:.4f}"
        )
        save_checkpoint(args.checkpoint_path, model, optimizer, scheduler, epoch, best_metric, args)
        if valid_loader is not None and val_stats["pearson"] > best_metric:
            best_metric = val_stats["pearson"]
            save_checkpoint(args.best_checkpoint_path, model, optimizer, scheduler, epoch, best_metric, args)


def run_inference(args: argparse.Namespace) -> None:
    device = torch.device("cpu")
    set_seed(args.seed)
    model, payload = load_checkpoint(args.checkpoint)
    model = model.to(device)
    test_loader = make_dataloader(
        args.test_csv,
        tokenizer_name=payload["args"]["text_model"] if payload.get("args") else args.text_model,
        max_audio_sec=payload["args"].get("max_audio_sec", args.max_audio_sec) if payload.get("args") else args.max_audio_sec,
        max_text_len=payload["args"].get("max_text_len", args.max_text_len) if payload.get("args") else args.max_text_len,
        batch_size=args.batch_size,
        shuffle=False,
        augment=False,
        num_workers=args.num_workers,
        seed=args.seed,
        id_col=args.id_col,
        audio_col=args.audio_col,
        text_col=args.text_col,
        score_col=args.score_col,
    )
    metrics = evaluate(model, test_loader, args.l1_weight, args.mse_weight, device)
    print(
        f"test_total={metrics['loss']:.4f} test_l1={metrics['l1']:.4f} test_mse={metrics['mse']:.4f} "
        f"test_pearson={metrics['pearson']:.4f} test_rmse={metrics['rmse']:.4f}"
    )
    rows: List[Tuple[int, str, str, float]] = []
    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            moved = move_batch_to_device(batch, device)
            scores, _ = model(moved.audio_inputs, moved.audio_attention_mask, moved.text_inputs)
            for row_idx, sid, true, pred in zip(batch.row_indices.tolist(), batch.sample_ids, batch.labels.tolist(), scores.cpu().tolist()):
                rows.append((int(row_idx), sid, "" if math.isnan(true) else f"{true:.6f}", float(pred)))
    rows.sort(key=lambda item: item[0])
    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", "true_score", "pred_score"])
        for _, sid, true, pred in rows:
            writer.writerow([sid, true, f"{pred:.6f}"])
    print(f"wrote {out_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio_model", default=DEFAULT_AUDIO_MODEL)
    parser.add_argument("--text_model", default=DEFAULT_TEXT_MODEL)
    parser.add_argument("--d_model", type=int, default=DEFAULT_D_MODEL)
    parser.add_argument("--max_audio_sec", type=float, default=DEFAULT_MAX_AUDIO_SEC)
    parser.add_argument("--max_text_len", type=int, default=DEFAULT_MAX_TEXT_LEN)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--eval_batch_size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr_seq", type=float, default=1e-5)
    parser.add_argument("--lr_head", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--l1_weight", type=float, default=1.0)
    parser.add_argument("--mse_weight", type=float, default=1.0)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--id_col", default=None)
    parser.add_argument("--audio_col", default=None)
    parser.add_argument("--text_col", default=None)
    parser.add_argument("--score_col", default=None)
    parser.add_argument("--checkpoint_path", default="checkpoint_last.pt")
    parser.add_argument("--best_checkpoint_path", default="checkpoint_best.pt")
    parser.add_argument("--train_csv", default=None)
    parser.add_argument("--valid_csv", default=None)
    parser.add_argument("--test_csv", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output_csv", default="preds.csv")
    return parser


def main_train(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if not args.train_csv:
        raise SystemExit("--train_csv is required")
    run_training(args)


def main_test(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if not args.test_csv:
        raise SystemExit("--test_csv is required")
    if not args.checkpoint:
        raise SystemExit("--checkpoint is required")
    run_inference(args)


if __name__ == "__main__":
    main_train()
