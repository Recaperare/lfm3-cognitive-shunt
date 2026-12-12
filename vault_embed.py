from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

logger = logging.getLogger("LFM3-VaultEmbed")

DEFAULT_EMBED_MODEL_PATH = r"C:\AI\Models\multilingual-e5-base"
DEFAULT_EMBED_MODEL_ID = "intfloat/multilingual-e5-base"


def quantize_unit_vectors_int8(vecs_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compress L2-normalized float32 embeddings (N, D) into per-vector scaled int8:
      scale_i = max(|v_i|) / 127.0
      q_i     = round(v_i / scale_i) in [-127, 127]
    Uses 100% of int8 dynamic range (~0.002 cosine error, 4x smaller than float32).
    """
    arr = np.asarray(vecs_f32, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    max_abs = np.max(np.abs(arr), axis=1).astype(np.float32)
    scales = np.where(max_abs > 1e-12, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(arr / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


def pack_int8_vector(vec_f32: np.ndarray) -> Tuple[bytes, float]:
    """Quantize a single L2-normalized float32 vector to (int8_bytes, float_scale)."""
    q, scales = quantize_unit_vectors_int8(vec_f32)
    return q[0].tobytes(), float(scales[0])


class LocalCpuEmbedder:
    """
    100% CPU-only offline multilingual embedding engine (0 MB GPU VRAM).
    Designed for intfloat/multilingual-e5-base (English, Arabic, German + 97 languages).
    Lazy-loaded on first use and thread-safe.
    """

    def __init__(
        self,
        model_path: str | Path = DEFAULT_EMBED_MODEL_PATH,
        model_id: str = DEFAULT_EMBED_MODEL_ID,
        dtype: str = "bfloat16",
        max_length: int = 512,
        query_prefix: str = "query: ",
        passage_prefix: str = "passage: ",
    ) -> None:
        self.model_path = Path(model_path)
        self.model_id = model_id
        self.dtype_name = (dtype or "bfloat16").strip().lower()
        self._torch_dtype = torch.bfloat16 if self.dtype_name in ("bf16", "bfloat16") else torch.float32
        self.max_length = max(64, min(512, int(max_length)))
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix

        self._lock = threading.Lock()
        self._tokenizer = None
        self._model = None
        self._dim: int = 0
        self._load_error: Optional[str] = None

    @property
    def is_available_on_disk(self) -> bool:
        return self.model_path.is_dir() and (self.model_path / "config.json").exists()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    def status(self) -> dict:
        return {
            "model_id": self.model_id,
            "model_path": str(self.model_path),
            "on_disk": self.is_available_on_disk,
            "loaded": self.is_loaded,
            "dtype": self.dtype_name,
            "dim": self._dim,
            "device": "cpu",
            "error": self._load_error,
        }

    def ensure_loaded(self) -> bool:
        if self.is_loaded:
            return True
        with self._lock:
            if self.is_loaded:
                return True
            if not self.is_available_on_disk:
                self._load_error = f"Offline embedding model not found at {self.model_path}"
                return False
            t0 = time.perf_counter()
            try:
                tok = AutoTokenizer.from_pretrained(
                    str(self.model_path),
                    local_files_only=True,
                )
                mdl = AutoModel.from_pretrained(
                    str(self.model_path),
                    local_files_only=True,
                    low_cpu_mem_usage=True,
                )
                mdl.to(device="cpu", dtype=self._torch_dtype)
                mdl.eval()
                hidden = int(getattr(mdl.config, "hidden_size", 0))
                self._tokenizer = tok
                self._model = mdl
                self._dim = hidden
                self._load_error = None
                logger.info(
                    "CPU embedding model loaded from %s (%s, dim=%d, 0 VRAM) in %.2fs",
                    self.model_path,
                    self.dtype_name,
                    self._dim,
                    time.perf_counter() - t0,
                )
                return True
            except Exception as exc:
                self._load_error = f"Embedder load failed: {exc}"
                logger.warning("%s", self._load_error)
                return False

    def unload(self) -> None:
        with self._lock:
            self._model = None
            self._tokenizer = None

    def _encode_batch_locked(self, prefixed_texts: Sequence[str]) -> np.ndarray:
        assert self._tokenizer is not None and self._model is not None
        enc = self._tokenizer(
            list(prefixed_texts),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        # Guarantee strictly CPU tensors (never touch CUDA)
        enc = {k: v.to("cpu") for k, v in enc.items()}
        with torch.inference_mode():
            out = self._model(**enc)
            last_hidden = out.last_hidden_state.float()
            mask = enc["attention_mask"].unsqueeze(-1).float()
            summed = (last_hidden * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1e-9)
            pooled = F.normalize(summed / counts, p=2, dim=1)
        return pooled.cpu().numpy().astype(np.float32, copy=False)

    def embed_query(self, text: str) -> Optional[np.ndarray]:
        """Encode a single search query into a 1D L2-normalized float32 vector (CPU-only)."""
        q = (text or "").strip()
        if not q or not self.ensure_loaded():
            return None
        with self._lock:
            vecs = self._encode_batch_locked([self.query_prefix + q])
            return vecs[0]

    def embed_passages(self, texts: Sequence[str], batch_size: int = 16) -> Optional[np.ndarray]:
        """Encode a sequence of document chunks into (N, D) L2-normalized float32 vectors (CPU-only)."""
        if not texts:
            return np.zeros((0, self._dim or 768), dtype=np.float32)
        if not self.ensure_loaded():
            return None
        bs = max(1, min(64, int(batch_size)))
        prefixed = [self.passage_prefix + (t or "").strip() for t in texts]
        parts: List[np.ndarray] = []
        with self._lock:
            for i in range(0, len(prefixed), bs):
                parts.append(self._encode_batch_locked(prefixed[i:i + bs]))
        return np.vstack(parts) if parts else np.zeros((0, self._dim), dtype=np.float32)