"""The two local models: one finds text by meaning, one re-orders results.

They run on this computer. They are downloaded only when someone asks for it,
and loading never touches the network.
"""

import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

EMBEDDING_INPUT_TOKENS = 512  # text past this is ignored by the embedding model


class Embedder(Protocol):
    def documents(self, texts: Sequence[str]) -> np.ndarray:
        """One unit-length row per text."""

    def query(self, text: str) -> np.ndarray: ...


class Reranker(Protocol):
    def scores(self, query: str, texts: Sequence[str]) -> list[float]: ...


@dataclass(frozen=True)
class LocalModelFile:
    name: str
    repository: str
    file: str
    megabytes: int
    purpose: str


EMBEDDING = LocalModelFile(
    "BAAI/bge-small-en-v1.5", "Qdrant/bge-small-en-v1.5-onnx-Q", "model_optimized.onnx", 67,
    "finds text by meaning",
)  # fmt: skip
RERANKER = LocalModelFile(
    "Xenova/ms-marco-MiniLM-L-6-v2", "Xenova/ms-marco-MiniLM-L-6-v2", "onnx/model.onnx", 80,
    "re-orders the best results",
)  # fmt: skip
LOCAL_MODELS = (EMBEDDING, RERANKER)


class LocalModels:
    """Shared by all sessions. Holds only read-only weights, never documents."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self._loaded: dict[str, object] = {}
        self._lock = threading.Lock()

    @property
    def missing(self) -> list[LocalModelFile]:
        return [model for model in LOCAL_MODELS if self._path(model) is None]

    def embedder(self) -> Embedder | None:
        return self._load(EMBEDDING, _FastEmbedder)

    def reranker(self) -> Reranker | None:
        return self._load(RERANKER, _FastReranker)

    def download(self, model: LocalModelFile) -> None:
        """Fetch one model from huggingface.co. Call this only when the user asks."""
        from fastembed import TextEmbedding
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.folder.mkdir(parents=True, exist_ok=True)
        kind = TextEmbedding if model is EMBEDDING else TextCrossEncoder
        kind(model.name, cache_dir=str(self.folder), lazy_load=True)

    def _path(self, model: LocalModelFile) -> Path | None:
        snapshots = self.folder / f"models--{model.repository.replace('/', '--')}" / "snapshots"
        for snapshot in snapshots.glob("*"):
            if all((snapshot / name).exists() for name in (model.file, "tokenizer.json", "config.json")):
                return snapshot
        return None

    def _load(self, model: LocalModelFile, wrapper: type):
        with self._lock:
            if model.name not in self._loaded:
                path = self._path(model)
                if path is None:
                    return None
                self._loaded[model.name] = wrapper(model.name, path)
            return self._loaded[model.name]


class _FastEmbedder:
    def __init__(self, name: str, path: Path) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(name, specific_model_path=str(path))

    def documents(self, texts: Sequence[str]) -> np.ndarray:
        # Small batches keep memory low on an 8 GB computer.
        return unit_rows(np.array(list(self._model.passage_embed(list(texts), batch_size=16))))

    def query(self, text: str) -> np.ndarray:
        return unit_rows(np.array(list(self._model.query_embed(text))))[0]


class _FastReranker:
    def __init__(self, name: str, path: Path) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(name, specific_model_path=str(path))

    def scores(self, query: str, texts: Sequence[str]) -> list[float]:
        return [float(score) for score in self._model.rerank(query, list(texts), batch_size=16)]


def unit_rows(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype="float32")
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(lengths == 0, 1, lengths)
