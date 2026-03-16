"""Artifact manifest contract for offline competition bundles."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .contracts import DEFAULT_SUBMISSION_CONTRACT
from ..retrieval.bm25_index import BM25Index, load_jsonl_corpus


@dataclass(frozen=True)
class ArtifactManifest:
    """Resolved manifest metadata for a prepared retrieval bundle."""

    artifact_id: str
    created_at: str
    corpus_version: str
    train_data_version: str
    code_version: str
    bundle_format_version: str
    retrievers: list[dict[str, object]]
    reranker: dict[str, object]
    paths: dict[str, Path]
    checks: dict[str, object]


def write_manifest(bundle_dir: Path, manifest: ArtifactManifest) -> Path:
    """Serialize a resolved manifest back to manifest.json in bundle_dir."""
    bundle_dir.mkdir(parents=True, exist_ok=True)

    serialized_paths: dict[str, str] = {}
    for key, path in manifest.paths.items():
        path_obj = Path(path)
        if path_obj.is_absolute():
            try:
                path_obj = path_obj.relative_to(bundle_dir)
            except ValueError as exc:
                raise ValueError(f"Manifest path '{key}' escapes bundle directory: {path}") from exc
        serialized_paths[key] = path_obj.as_posix()

    payload = {
        "artifact_id": manifest.artifact_id,
        "created_at": manifest.created_at,
        "corpus_version": manifest.corpus_version,
        "train_data_version": manifest.train_data_version,
        "code_version": manifest.code_version,
        "bundle_format_version": manifest.bundle_format_version,
        "retrievers": manifest.retrievers,
        "reranker": manifest.reranker,
        "paths": serialized_paths,
        "checks": manifest.checks,
    }
    manifest_path = bundle_dir / "manifest.json"
    manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest_path


def load_manifest(path: Path) -> ArtifactManifest:
    """Load and validate a bundle manifest from disk."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    bundle_dir = path.parent

    _validate_declared_paths(bundle_dir, payload.get("paths", {}))

    required_fields = {
        "artifact_id",
        "created_at",
        "corpus_version",
        "train_data_version",
        "code_version",
        "bundle_format_version",
        "retrievers",
        "reranker",
        "paths",
        "checks",
    }
    missing = required_fields - set(payload)
    if missing:
        raise ValueError(f"Manifest missing required fields: {sorted(missing)}")

    manifest = ArtifactManifest(
        artifact_id=str(payload["artifact_id"]),
        created_at=str(payload["created_at"]),
        corpus_version=str(payload["corpus_version"]),
        train_data_version=str(payload["train_data_version"]),
        code_version=str(payload["code_version"]),
        bundle_format_version=str(payload["bundle_format_version"]),
        retrievers=list(payload["retrievers"]),
        reranker=dict(payload["reranker"]),
        paths={
            name: bundle_dir / str(relative_path)
            for name, relative_path in dict(payload["paths"]).items()
        },
        checks=dict(payload["checks"]),
    )
    validate_bundle_files(bundle_dir, manifest)
    return manifest


def validate_bundle_files(bundle_dir: Path, manifest: ArtifactManifest) -> None:
    """Fail fast when a prepared bundle is incomplete or incompatible."""
    missing_path_keys = [
        key for key in DEFAULT_SUBMISSION_CONTRACT.artifact_path_keys if key not in manifest.paths
    ]
    if missing_path_keys:
        raise ValueError(f"Manifest missing required artifact paths: {missing_path_keys}")

    for key, path in manifest.paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Manifest path '{key}' does not exist: {path}")
        try:
            path.relative_to(bundle_dir)
        except ValueError as exc:
            raise ValueError(f"Manifest path '{key}' escapes bundle directory: {path}") from exc

    if manifest.bundle_format_version != DEFAULT_SUBMISSION_CONTRACT.bundle_format_version:
        raise ValueError(
            "Bundle format version mismatch: "
            f"expected {DEFAULT_SUBMISSION_CONTRACT.bundle_format_version}, "
            f"got {manifest.bundle_format_version}"
        )

    if not manifest.retrievers:
        raise ValueError("Manifest must declare at least one retriever")

    for retriever in manifest.retrievers:
        required_retriever_keys = {"name", "model_name", "top_k"}
        missing = required_retriever_keys - set(retriever)
        if missing:
            raise ValueError(f"Retriever metadata missing required keys: {sorted(missing)}")

    required_check_keys = {"python", "min_notebook_code_version"}
    missing_check_keys = required_check_keys - set(manifest.checks)
    if missing_check_keys:
        raise ValueError(f"Manifest checks missing required keys: {sorted(missing_check_keys)}")


def _validate_declared_paths(bundle_dir: Path, raw_paths: object) -> None:
    if not isinstance(raw_paths, dict):
        return

    for key, relative_path in raw_paths.items():
        candidate = bundle_dir / str(relative_path)
        if not candidate.exists():
            raise FileNotFoundError(f"Manifest path '{key}' does not exist: {candidate}")


def load_bundle_arrays(
    bundle_dir: Path,
    manifest: ArtifactManifest,
) -> tuple[list[str], np.ndarray, BM25Index, list[str]]:
    """Load the prepared bundle assets needed by the inference entrypoint."""
    del bundle_dir
    candidate_citations = json.loads(manifest.paths["candidate_citations"].read_text(encoding="utf-8"))
    candidate_dense = np.load(manifest.paths["candidate_dense"])
    bm25_index = BM25Index.load(manifest.paths["bm25_index"])

    corpus = load_jsonl_corpus(manifest.paths["candidate_docs"])
    corpus_citations = [str(row.get("citation", "")) for row in corpus]
    rerank_documents = [str(row.get("rerank_document", row.get("retrieval_document", ""))) for row in corpus]

    if len(candidate_citations) != len(rerank_documents):
        raise ValueError(
            "Bundle candidate_docs length does not match candidate_citations: "
            f"{len(rerank_documents)} != {len(candidate_citations)}"
        )
    if candidate_dense.shape[0] != len(candidate_citations):
        raise ValueError(
            "Bundle candidate_dense rows do not match candidate_citations: "
            f"{candidate_dense.shape[0]} != {len(candidate_citations)}"
        )
    if len(bm25_index.documents) != len(candidate_citations):
        raise ValueError(
            "Bundle bm25 document count does not match candidate_citations: "
            f"{len(bm25_index.documents)} != {len(candidate_citations)}"
        )
    if corpus_citations and corpus_citations != [str(citation) for citation in candidate_citations]:
        raise ValueError("Bundle candidate_docs citations are not aligned with candidate_citations")

    bm25_citations = [str(doc.get("citation", "")) for doc in bm25_index.documents]
    if bm25_citations and bm25_citations != [str(citation) for citation in candidate_citations]:
        raise ValueError("Bundle bm25 citations are not aligned with candidate_citations")

    return list(candidate_citations), np.asarray(candidate_dense, dtype=np.float32), bm25_index, rerank_documents
