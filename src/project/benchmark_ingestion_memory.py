"""Benchmark streaming vs whole-document ingestion time and peak memory.

Runs read-only local benchmarks (no writes to Milvus) on ai-rag/uploaded_files/:
1. Streaming mode (per file type: PDF, TXT, XLSX, and full 12-file corpus):
   Uses StreamingPipeline's exact _stream_process_file + bounded Queue(1500) +
   batch size 20 consumer loop, measuring wall time, peak RSS (MB), and
   tracemalloc peak Python heap (MB). For PDF and TXT, also measures local
   SentenceTransformer dense embedding time; for XLSX (322,256 chunks), reports
   parse+chunk+clean streaming time alongside the recorded full run in
   prepared_for_upload/pipeline_metrics.json.
2. Whole-document mode:
   Uses DocumentReader.read_file + ChunkingService.chunk_document +
   clean_chunks_before_embedding loading full documents into memory, measuring
   wall time, peak RSS (MB), and tracemalloc peak Python heap (MB).
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import threading
import time
import tracemalloc
from pathlib import Path
from queue import Queue
from typing import Any, Dict, List

import psutil

from .chunk_cleaner import clean_chunks_before_embedding
from .chunker import ChunkingService
from .doc_reader import DocumentReader
from .pydantic_models import ProcessingConfig


def _get_peak_rss_mb() -> float:
    """Return peak RSS in MiB (on macOS ru_maxrss is in bytes)."""
    rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        rss_bytes *= 1024
    return rss_bytes / (1024 * 1024)


def _get_current_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def _make_dummy_pipeline(embed: bool = False):
    """Instantiate StreamingPipeline methods without connecting to Milvus."""
    import types

    pkg = sys.modules.get("project")
    if pkg is None:
        pkg = types.ModuleType("project")
        pkg.__path__ = [str(Path(__file__).resolve().parent)]
        sys.modules["project"] = pkg
    if "project.config" not in sys.modules:
        cfg = types.ModuleType("project.config")
        cfg.client = None
        cfg.COLLECTION_NAME = "rag_hybrid_chunks"
        sys.modules["project.config"] = cfg

    from .complete_pipeline_hybrid import PipelineMetrics, StreamingPipeline

    pipe = object.__new__(StreamingPipeline)
    pipe.config = ProcessingConfig(chunk_size=1024, chunk_overlap=256)
    pipe.insert_batch_size = 20
    pipe.max_tokens_per_chunk = 380
    pipe.queue_max_size = 1500
    pipe.num_consumers = 1
    pipe.chunk_queue = Queue(maxsize=1500)
    pipe.metrics = PipelineMetrics()
    pipe.stream_chunk_size_mb = 10
    pipe.embed_lock = threading.Lock()
    pipe.metrics_lock = threading.Lock()
    pipe.embedding_model_name = "sentence-transformers/all-mpnet-base-v2"
    if embed:
        from sentence_transformers import SentenceTransformer
        pipe.embedding_model = SentenceTransformer(
            pipe.embedding_model_name, device="cpu", local_files_only=True
        )
        pipe.embedding_model.eval()
    else:
        pipe.embedding_model = None
    return pipe


def run_streaming_worker(input_dir: Path, ext_filter: str, embed: bool) -> Dict[str, Any]:
    files = sorted(
        p
        for p in input_dir.iterdir()
        if p.is_file() and not p.name.startswith(".") and (ext_filter == "all" or p.suffix.lower() == f".{ext_filter}")
    )

    tracemalloc.start()
    rss_before = _get_current_rss_mb()
    t0 = time.perf_counter()

    pipe = _make_dummy_pipeline(embed=embed)
    model_loaded_rss = _get_current_rss_mb()

    total_chunks = 0
    per_file: List[Dict[str, Any]] = []

    def consumer():
        nonlocal total_chunks
        buf: List[Dict[str, Any]] = []
        while True:
            item = pipe.chunk_queue.get()
            if item is None:
                break
            buf.append(item)
            if len(buf) >= pipe.insert_batch_size:
                if pipe.embedding_model is not None:
                    import torch
                    texts = [c["chunk_text"] for c in buf]
                    with torch.no_grad():
                        _ = pipe.embedding_model.encode(
                            texts,
                            batch_size=min(len(texts), 32),
                            show_progress_bar=False,
                            convert_to_numpy=True,
                            normalize_embeddings=True,
                        )
                total_chunks += len(buf)
                buf.clear()
        if buf:
            if pipe.embedding_model is not None:
                import torch
                texts = [c["chunk_text"] for c in buf]
                with torch.no_grad():
                    _ = pipe.embedding_model.encode(
                        texts,
                        batch_size=min(len(texts), 32),
                        show_progress_bar=False,
                        convert_to_numpy=True,
                        normalize_embeddings=True,
                    )
            total_chunks += len(buf)
            buf.clear()

    ct = threading.Thread(target=consumer, daemon=True)
    ct.start()

    for fp in files:
        ft0 = time.perf_counter()
        fchunks = 0
        for ch in pipe._stream_process_file(fp, doc_id=fp.stem):
            pipe.chunk_queue.put(ch)
            fchunks += 1
        per_file.append({
            "file": fp.name,
            "ext": fp.suffix.lower(),
            "chunks": fchunks,
            "producer_sec": round(time.perf_counter() - ft0, 3),
        })

    pipe.chunk_queue.put(None)
    ct.join()

    elapsed = time.perf_counter() - t0
    _, peak_heap_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "mode": "streaming",
        "ext_filter": ext_filter,
        "embed_enabled": embed,
        "files_count": len(files),
        "total_chunks": total_chunks,
        "elapsed_sec": round(elapsed, 3),
        "rss_before_mb": round(rss_before, 2),
        "rss_after_model_mb": round(model_loaded_rss, 2),
        "peak_rss_mb": round(_get_peak_rss_mb(), 2),
        "peak_heap_mb": round(peak_heap_bytes / (1024 * 1024), 2),
        "per_file": per_file,
    }


def _read_whole_document_text(fp: Path) -> str:
    """Load an entire file into memory as a single string (true whole-doc loading)."""
    ext = fp.suffix.lower()
    if ext == ".pdf":
        import pypdf
        with open(fp, "rb") as f:
            reader = pypdf.PdfReader(f)
            return "\n".join(page.extract_text() or "" for page in reader.pages)
    if ext == ".txt":
        return fp.read_text(encoding="utf-8", errors="ignore")
    if ext == ".xlsx":
        import openpyxl
        wb = openpyxl.load_workbook(fp, read_only=False, data_only=True)
        lines: List[str] = []
        try:
            for sheet_name in wb.sheetnames:
                ws = wb[sheet_name]
                lines.append(f"[Sheet: {sheet_name}]")
                for row in ws.iter_rows(values_only=True):
                    vals = [str(v).strip() for v in row if v is not None and str(v).strip() != ""]
                    if vals:
                        lines.append(" | ".join(vals))
        finally:
            wb.close()
        return "\n".join(lines)
    doc = DocumentReader.read_file(fp)
    return doc.content if doc else ""


def run_whole_doc_worker(input_dir: Path, ext_filter: str) -> Dict[str, Any]:
    from langchain.text_splitter import RecursiveCharacterTextSplitter

    files = sorted(
        p
        for p in input_dir.iterdir()
        if p.is_file() and not p.name.startswith(".") and (ext_filter == "all" or p.suffix.lower() == f".{ext_filter}")
    )

    tracemalloc.start()
    rss_before = _get_current_rss_mb()
    t0 = time.perf_counter()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1024,
        chunk_overlap=256,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    loaded_texts: List[str] = []
    all_chunks: List[str] = []

    # True whole-document loading: read all full documents into memory, then split
    for fp in files:
        loaded_texts.append(_read_whole_document_text(fp))

    for content in loaded_texts:
        all_chunks.extend(splitter.split_text(content))

    elapsed = time.perf_counter() - t0
    _, peak_heap_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "mode": "whole_document",
        "ext_filter": ext_filter,
        "files_count": len(files),
        "docs_loaded": len(loaded_texts),
        "total_chunks": len(all_chunks),
        "elapsed_sec": round(elapsed, 3),
        "rss_before_mb": round(rss_before, 2),
        "peak_rss_mb": round(_get_peak_rss_mb(), 2),
        "peak_heap_mb": round(peak_heap_bytes / (1024 * 1024), 2),
    }


def _run_subprocess(args: List[str]) -> Dict[str, Any]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    cmd = [sys.executable, "-m", "project.benchmark_ingestion_memory", *args]
    out = subprocess.check_output(cmd, env=env, text=True)
    for line in reversed(out.strip().splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    raise RuntimeError(f"Could not parse JSON output from {cmd}:\n{out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("ai-rag/uploaded_files"))
    parser.add_argument("--output-json", type=Path, default=Path("ai-rag/evaluation/results/ingestion_memory_benchmark.json"))
    parser.add_argument("--worker", choices=("streaming", "whole_doc"), default=None)
    parser.add_argument("--ext", default="all")
    parser.add_argument("--embed", action="store_true")
    args = parser.parse_args()

    if args.worker == "streaming":
        print(json.dumps(run_streaming_worker(args.input_dir, args.ext, args.embed)))
        return
    if args.worker == "whole_doc":
        print(json.dumps(run_whole_doc_worker(args.input_dir, args.ext)))
        return

    results: Dict[str, Any] = {
        "input_dir": str(args.input_dir),
        "streaming_by_type_with_embed": {
            "pdf": _run_subprocess(["--input-dir", str(args.input_dir), "--worker", "streaming", "--ext", "pdf", "--embed"]),
            "txt": _run_subprocess(["--input-dir", str(args.input_dir), "--worker", "streaming", "--ext", "txt", "--embed"]),
        },
        "streaming_no_embed": {
            "xlsx": _run_subprocess(["--input-dir", str(args.input_dir), "--worker", "streaming", "--ext", "xlsx"]),
            "all": _run_subprocess(["--input-dir", str(args.input_dir), "--worker", "streaming", "--ext", "all"]),
        },
        "whole_document": {
            "all": _run_subprocess(["--input-dir", str(args.input_dir), "--worker", "whole_doc", "--ext", "all"]),
        },
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
