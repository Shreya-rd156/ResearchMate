"""A FAISS cosine-similarity index plus the chunk metadata it belongs to.

FAISS stores vectors only, so the passage text and citation fields are saved
next to it as JSON. The order of the vectors and the order of the chunk list
must stay the same. `IndexFlatIP` is exact inner-product search; because both
the stored and query vectors are normalised, the score is cosine similarity.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import faiss
import numpy as np

from core.chunker import Chunk
from core.exceptions import IndexingError

logger = logging.getLogger("researchmate")

INDEX_FILENAME = "papers.faiss"
CHUNKS_FILENAME = "chunks.json"
MANIFEST_FILENAME = "manifest.json"
INDEX_VERSION = 1

_CHUNK_FIELDS = {
    "chunk_id",
    "paper_hash",
    "paper_name",
    "title",
    "page_number",
    "chunk_index",
    "text",
    "char_count",
    "section",
}


@dataclass(frozen=True)
class SearchHit:
    """One retrieved chunk and its cosine similarity score."""

    chunk: Chunk
    score: float
    vector_index: int = -1


class VectorStore:
    """A searchable set of chunks from the current paper library."""

    def __init__(
        self,
        chunks: list[Chunk],
        vectors: np.ndarray,
        *,
        model_name: str,
        paper_meta: list[dict] | None = None,
    ) -> None:
        matrix = np.array(vectors, dtype=np.float32, copy=True)
        if matrix.ndim != 2 or matrix.shape[0] != len(chunks) or matrix.shape[1] == 0:
            raise ValueError("vectors must be a 2-D matrix with one row per chunk.")

        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        matrix = matrix / norms

        self.chunks = list(chunks)
        self.model_name = model_name
        self.dimension = int(matrix.shape[1])
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(matrix)
        self.paper_meta = list(paper_meta or [])

    @classmethod
    def from_index(
        cls,
        index,
        chunks: list[Chunk],
        *,
        model_name: str,
        paper_meta: list[dict] | None = None,
    ) -> "VectorStore":
        """Wrap an index loaded from disk without rebuilding its vectors."""
        if int(index.ntotal) != len(chunks):
            raise IndexingError(
                "The saved search index does not match its chunk metadata."
            )
        store = cls.__new__(cls)
        store.index = index
        store.chunks = list(chunks)
        store.model_name = model_name
        store.dimension = int(index.d)
        store.paper_meta = list(paper_meta or [])
        return store

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def paper_hashes(self) -> list[str]:
        """Paper hashes in the order their first chunk appears."""
        return list(dict.fromkeys(chunk.paper_hash for chunk in self.chunks))

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> list[SearchHit]:
        """Return the closest chunks, highest cosine similarity first."""
        if top_k < 1 or not self.chunks:
            return []

        query = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
        if query.shape[1] != self.dimension:
            raise ValueError(
                f"Query has {query.shape[1]} dimensions; the index has {self.dimension}."
            )
        norm = float(np.linalg.norm(query))
        if norm:
            query = query / norm

        count = min(int(top_k), len(self.chunks))
        scores, indices = self.index.search(query, count)
        hits: list[SearchHit] = []
        for score, index in zip(scores[0], indices[0]):
            if index < 0:
                continue
            hits.append(
                SearchHit(
                    chunk=self.chunks[int(index)],
                    score=float(score),
                    vector_index=int(index),
                )
            )
        return hits

    def reconstruct(self, indices: list[int]) -> np.ndarray:
        """Return the stored vectors for the given FAISS row numbers."""
        if not indices:
            return np.empty((0, self.dimension), dtype=np.float32)
        rows = np.empty((len(indices), self.dimension), dtype=np.float32)
        for position, index in enumerate(indices):
            row = int(index)
            if row < 0 or row >= len(self.chunks):
                raise ValueError(f"Vector index {row} is outside the store.")
            self.index.reconstruct(row, rows[position])
        return rows

    def save(self, directory: Path) -> None:
        """Write the FAISS index, chunk metadata and a small manifest."""
        if not self.chunks:
            raise IndexingError("There are no chunks to save.")

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        index_path = directory / INDEX_FILENAME
        index_temp = directory / f".{INDEX_FILENAME}.tmp"
        faiss.write_index(self.index, str(index_temp))
        os.replace(index_temp, index_path)

        chunks_payload = [chunk.to_dict() for chunk in self.chunks]
        _write_json_atomic(directory / CHUNKS_FILENAME, chunks_payload)

        manifest = {
            "version": INDEX_VERSION,
            "embedding_model": self.model_name,
            "dimension": self.dimension,
            "chunk_count": len(self.chunks),
            "paper_count": len(self.paper_hashes),
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "papers": self.paper_meta,
        }
        _write_json_atomic(directory / MANIFEST_FILENAME, manifest)

    @classmethod
    def load(cls, directory: Path) -> "VectorStore | None":
        """Read a saved index, or return None when no index has been saved."""
        directory = Path(directory)
        index_path = directory / INDEX_FILENAME
        chunks_path = directory / CHUNKS_FILENAME
        manifest_path = directory / MANIFEST_FILENAME

        if not any(path.exists() for path in (index_path, chunks_path, manifest_path)):
            return None
        if not all(path.exists() for path in (index_path, chunks_path, manifest_path)):
            raise IndexingError(
                "The saved search index is incomplete. Remove the files in "
                "data/index and build the index again."
            )

        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            chunk_payload = json.loads(chunks_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise IndexingError("The saved search index metadata could not be read.") from exc

        if not isinstance(manifest, dict) or manifest.get("version") != INDEX_VERSION:
            raise IndexingError("The saved search index uses an unsupported format.")
        if not isinstance(chunk_payload, list):
            raise IndexingError("The saved chunk metadata is not a list.")

        try:
            chunks = [_chunk_from_payload(item) for item in chunk_payload]
        except (KeyError, TypeError, ValueError) as exc:
            raise IndexingError("The saved chunk metadata is damaged.") from exc

        try:
            index = faiss.read_index(str(index_path))
        except Exception as exc:
            raise IndexingError("The saved FAISS index could not be read.") from exc

        if int(manifest.get("dimension", -1)) != int(index.d):
            raise IndexingError("The saved index dimension does not match its manifest.")
        if int(manifest.get("chunk_count", -1)) != len(chunks):
            raise IndexingError("The saved index has a different number of chunks.")

        return cls.from_index(
            index,
            chunks,
            model_name=str(manifest.get("embedding_model") or ""),
            paper_meta=list(manifest.get("papers") or []),
        )


def clear_index_files(directory: Path) -> None:
    """Delete a saved index and its metadata, ignoring files that are absent."""
    directory = Path(directory)
    for name in (INDEX_FILENAME, CHUNKS_FILENAME, MANIFEST_FILENAME):
        try:
            (directory / name).unlink()
        except FileNotFoundError:
            continue


def _chunk_from_payload(item: dict) -> Chunk:
    """Rebuild a chunk from saved JSON, tolerating older index files."""
    fields = {key: item[key] for key in _CHUNK_FIELDS if key in item}
    fields.setdefault("section", "")
    if "paper_hash" not in fields:
        fields["paper_hash"] = item.get("file_hash", "")
    return Chunk(**fields)


def _write_json_atomic(path: Path, payload) -> None:
    """Write JSON to a temporary file, then swap it into place."""
    temp = path.with_name(f".{path.name}.tmp")
    temp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(temp, path)
