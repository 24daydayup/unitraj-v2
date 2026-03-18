# -*- coding: utf-8 -*-
"""
Toy utilities for saving UniTraj first-stage outputs for diffusion refinement training.

Design goals:
- Zero impact on existing training/eval unless enabled by CLI flag (toy_dump_dir is set).
- Minimal dependencies (torch + stdlib only).
- Sharded saving to avoid huge single files.
"""

from __future__ import annotations

import os
import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

import numpy as np
import torch


def _ensure_list_ids(x: Any, fallback_start: int, bsz: int) -> List[Union[int, str]]:
    """Convert various ID formats to a python list."""
    if x is None:
        return list(range(fallback_start, fallback_start + bsz))
    if isinstance(x, (list, tuple)):
        return list(x)
    if torch.is_tensor(x):
        x = x.detach().cpu()
        if x.ndim == 0:
            return [int(x.item())]
        # handle [B] or [B, ...]
        if x.ndim >= 1:
            # if string-like IDs were stored as object, they won't be tensors anyway
            return [int(v) for v in x.reshape(-1).tolist()[:bsz]]
    # single scalar
    try:
        return [int(x)]
    except Exception:
        return [str(x)]


def _to_cpu(t: Any) -> Any:
    """Detach tensors and move to CPU. Leave non-tensors unchanged."""
    if torch.is_tensor(t):
        return t.detach().cpu()
    return t


@dataclass
class ToyDumpMeta:
    version: int = 1
    created_at_unix: float = 0.0
    split: str = "unknown"
    note: str = ""


class ToyDumper:
    """
    Save per-sample pairs: (unitraj_pred, gt, mask, attention_mask, extra).

    Saved file schema (torch.save):
    {
        "meta": {...},
        "samples": [
            {
                "sample_id": int|str,
                "pred": Tensor,
                "gt": Tensor,
                "mask": Tensor|None,
                "attention_mask": Tensor|None,
                "extra": {k: Tensor|Any, ...}
            },
            ...
        ]
    }
    """
    def __init__(
        self,
        dump_dir: Optional[str],
        split: str = "train",
        shard_size: int = 1024,
        enabled: bool = True,
        note: str = "",
    ) -> None:
        self.enabled = bool(enabled and dump_dir)
        self.split = split
        self.shard_size = int(shard_size)
        self.dump_dir = Path(dump_dir) if dump_dir else None
        self.note = note

        self._samples: List[Dict[str, Any]] = []
        self._seen: int = 0
        self._shard_idx: int = 0

        if self.enabled:
            self.dump_dir.mkdir(parents=True, exist_ok=True)
            # write a lightweight config marker (safe even if multiple runs)
            marker = self.dump_dir / "TOY_DUMP_INFO.json"
            if not marker.exists():
                marker.write_text(
                    json.dumps(
                        {
                            "created_at_unix": time.time(),
                            "version": 1,
                            "format": "torch_save_shards",
                        },
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )

    def add_batch(
        self,
        sample_ids: Any,
        pred: Any,
        gt: Any,
        mask: Optional[Any] = None,
        attention_mask: Optional[Any] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not self.enabled:
            return

        pred = _to_cpu(pred)
        gt = _to_cpu(gt)
        mask = _to_cpu(mask) if mask is not None else None
        attention_mask = _to_cpu(attention_mask) if attention_mask is not None else None
        extra = dict(extra or {})
        extra = {k: _to_cpu(v) for k, v in extra.items()}

        # infer batch size
        bsz = None
        for cand in (pred, gt, mask, attention_mask):
            if torch.is_tensor(cand) and cand.ndim >= 1:
                bsz = int(cand.shape[0])
                break
        if bsz is None:
            raise ValueError("ToyDumper.add_batch: cannot infer batch size from inputs.")

        ids = _ensure_list_ids(sample_ids, fallback_start=self._seen, bsz=bsz)
        if len(ids) != bsz:
            # best-effort: truncate/pad
            ids = (ids + list(range(self._seen + len(ids), self._seen + bsz)))[:bsz]

        def _slice(v: Any, i: int) -> Any:
            if torch.is_tensor(v) and v.ndim >= 1 and v.shape[0] == bsz:
                return v[i]
            if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == bsz:
                return v[i]
            if isinstance(v, (list, tuple)) and len(v) == bsz:
                return v[i]
            return v

        for i in range(bsz):
            self._samples.append(
                {
                    "sample_id": ids[i],
                    "pred": _slice(pred, i),
                    "gt": _slice(gt, i),
                    "mask": _slice(mask, i) if mask is not None else None,
                    "attention_mask": _slice(attention_mask, i) if attention_mask is not None else None,
                    "extra": {k: _slice(v, i) for k, v in extra.items()},
                }
            )

        self._seen += bsz
        if len(self._samples) >= self.shard_size:
            self.flush()

    def flush(self) -> Optional[Path]:
        if not self.enabled:
            return None
        if not self._samples:
            return None

        meta = ToyDumpMeta(
            version=1,
            created_at_unix=time.time(),
            split=self.split,
            note=self.note,
        )

        shard_path = self.dump_dir / f"{self.split}_shard{self._shard_idx:05d}.pt"
        payload = {"meta": asdict(meta), "samples": self._samples}
        torch.save(payload, shard_path)

        self._samples = []
        self._shard_idx += 1
        return shard_path

    def close(self) -> None:
        if not self.enabled:
            return
        self.flush()
