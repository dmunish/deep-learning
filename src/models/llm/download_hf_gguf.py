"""Resumable multi-connection Hugging Face GGUF downloader + local Ollama registration.

Bypasses `hf-xet` stalls on Windows by streaming directly from Hugging Face's CDN
(`https://huggingface.co/<repo_id>/resolve/main/<filename>`) using parallel HTTP
Range workers with per-part `.part` resume files and live throughput reporting.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import subprocess
import threading
import time
from pathlib import Path
from typing import Sequence

import requests

from src.config import add_config_arg, get_config, load_config

_LLM_CFG = get_config().models.llm
HF_DEFAULT_REPO = _LLM_CFG.hf_repo
HF_DEFAULT_FILE = _LLM_CFG.hf_file


def resolve_hf_url_and_size(repo_id: str, filename: str) -> tuple[str, int]:
    """Resolve the direct CDN URL and exact byte length of a Hugging Face file."""
    url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
    resp = requests.get(url, headers={"Range": "bytes=0-0"}, allow_redirects=True, stream=True, timeout=30)
    resp.raise_for_status()
    cr = resp.headers.get("Content-Range", "")
    final_url = resp.url
    resp.close()
    if "/" not in cr:
        raise RuntimeError(f"Server did not return Content-Range for {url}: {resp.headers}")
    total_bytes = int(cr.split("/")[1])
    return final_url, total_bytes


def _download_segment(
    url: str,
    part_path: Path,
    start_byte: int,
    end_byte: int,
    progress_counter: list[int],
    lock: threading.Lock,
) -> None:
    """Download inclusive byte range `[start_byte, end_byte]` into `part_path` with resume."""
    expected_len = end_byte - start_byte + 1
    sess = requests.Session()

    for attempt in range(8):
        existing = part_path.stat().st_size if part_path.exists() else 0
        if existing >= expected_len:
            return
        cur_start = start_byte + existing
        headers = {"Range": f"bytes={cur_start}-{end_byte}"}
        try:
            with sess.get(url, headers=headers, stream=True, timeout=(30, 120)) as r:
                if r.status_code != 206:
                    raise RuntimeError(f"Expected HTTP 206 Partial Content, got {r.status_code}")
                with open(part_path, "ab" if existing > 0 else "wb") as fh:
                    for chunk in r.iter_content(chunk_size=1 << 19):
                        if chunk:
                            fh.write(chunk)
                            with lock:
                                progress_counter[0] += len(chunk)
            if part_path.stat().st_size == expected_len:
                return
        except Exception as exc:
            if attempt == 7:
                raise RuntimeError(f"Segment {part_path.name} failed after 8 attempts: {exc}") from exc
            time.sleep(min(2.0 * (attempt + 1), 10.0))


def download_hf_file_parallel(
    repo_id: str,
    filename: str,
    dest_dir: Path,
    num_workers: int = 4,
) -> Path:
    """Download `filename` from Hugging Face `repo_id` into `dest_dir` using parallel Range streams."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_path = dest_dir / filename

    cdn_url, total_bytes = resolve_hf_url_and_size(repo_id, filename)
    if out_path.exists() and out_path.stat().st_size == total_bytes:
        print(f"Already downloaded: {out_path} ({total_bytes / (1024**3):.2f} GiB)", flush=True)
        return out_path

    seg_size = (total_bytes + num_workers - 1) // num_workers
    segments: list[tuple[Path, int, int]] = []
    initial_done = 0

    for i in range(num_workers):
        s = i * seg_size
        e = min(total_bytes - 1, (i + 1) * seg_size - 1)
        if s > e:
            break
        p = dest_dir / f"{filename}.part{i:02d}"
        if p.exists():
            sz = p.stat().st_size
            if sz > (e - s + 1):
                p.unlink()
            else:
                initial_done += sz
        segments.append((p, s, e))

    progress = [initial_done]
    lock = threading.Lock()
    stop_event = threading.Event()
    t0 = time.perf_counter()

    def _reporter() -> None:
        last_bytes = initial_done
        last_t = t0
        while not stop_event.wait(10.0):
            now = time.perf_counter()
            with lock:
                cur = progress[0]
            dt = max(now - last_t, 1e-3)
            inst_mbps = ((cur - last_bytes) / (1024**2)) / dt
            avg_mbps = ((cur - initial_done) / (1024**2)) / max(now - t0, 1e-3)
            pct = 100.0 * cur / total_bytes
            rem_s = ((total_bytes - cur) / (1024**2)) / max(avg_mbps, 0.05)
            print(
                f"  [HF Download] {pct:5.1f}% | {cur/(1024**2):7.1f} / {total_bytes/(1024**2):.1f} MiB "
                f"| now {inst_mbps:.2f} MiB/s (avg {avg_mbps:.2f} MiB/s) | ETA {rem_s/60:.1f} min",
                flush=True,
            )
            last_bytes = cur
            last_t = now

    print(
        f"Downloading {repo_id}/{filename} ({total_bytes/(1024**3):.2f} GiB) with {len(segments)} parallel streams...",
        flush=True,
    )
    rep_thread = threading.Thread(target=_reporter, daemon=True)
    rep_thread.start()

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(segments)) as pool:
            futs = [
                pool.submit(_download_segment, cdn_url, p, s, e, progress, lock)
                for p, s, e in segments
            ]
            for f in concurrent.futures.as_completed(futs):
                f.result()
    finally:
        stop_event.set()
        rep_thread.join(timeout=2.0)

    print("Merging segments...", flush=True)
    tmp_merged = dest_dir / f"{filename}.merging"
    with open(tmp_merged, "wb") as out_fh:
        for p, _s, _e in segments:
            with open(p, "rb") as in_fh:
                while True:
                    buf = in_fh.read(1 << 22)
                    if not buf:
                        break
                    out_fh.write(buf)

    if tmp_merged.stat().st_size != total_bytes:
        raise RuntimeError(f"Merged size mismatch: {tmp_merged.stat().st_size} != {total_bytes}")

    tmp_merged.replace(out_path)
    for p, _s, _e in segments:
        p.unlink(missing_ok=True)

    elapsed = time.perf_counter() - t0
    print(f"Completed HF download in {elapsed/60:.1f} min -> {out_path}", flush=True)
    return out_path


def register_gguf_in_ollama(gguf_path: Path, model_tag: str = "qwen3-8b-hf") -> None:
    """Register a local Hugging Face Qwen3 GGUF file in Ollama with Qwen3's chat template."""
    modelfile_path = gguf_path.parent / "Modelfile.qwen3"
    # Official Qwen3 ChatML template with native Ollama .Thinking toggle support
    gguf_posix = str(gguf_path.resolve()).replace("\\", "/")
    modelfile_text = f'''FROM "{gguf_posix}"

TEMPLATE """{{{{- if .System }}}}<|im_start|>system
{{{{ .System }}}}<|im_end|>
{{{{ end }}}}{{{{- range .Messages }}}}{{{{- if eq .Role "user" }}}}<|im_start|>user
{{{{ .Content }}}}<|im_end|>
{{{{ else if eq .Role "assistant" }}}}<|im_start|>assistant
{{{{- if .Thinking }}}}
<think>
{{{{ .Thinking }}}}
</think>

{{{{- end }}}}{{{{ .Content }}}}<|im_end|>
{{{{ end }}}}{{{{- end }}}}<|im_start|>assistant
{{{{- if not .Think }}}}
<think>

</think>

{{{{- end }}}}"""

PARAMETER stop "<|im_start|>"
PARAMETER stop "<|im_end|>"
'''
    modelfile_path.write_text(modelfile_text, encoding="utf-8")
    print(f"Registering {gguf_path.name} in Ollama as '{model_tag}'...", flush=True)
    subprocess.run(["ollama", "create", model_tag, "-f", str(modelfile_path)], check=True)
    print(f"Registered '{model_tag}' successfully.", flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download Qwen3-8B GGUF from Hugging Face and register in Ollama.")
    add_config_arg(parser)
    parser.add_argument("--repo-id", type=str, default=None)
    parser.add_argument("--filename", type=str, default=None)
    parser.add_argument("--dest-dir", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--ollama-tag", type=str, default=None)
    parser.add_argument("--skip-ollama-register", action="store_true")
    args = parser.parse_args(argv)

    app_cfg = load_config(args.config) if args.config else get_config()
    lc = app_cfg.models.llm
    repo_id = args.repo_id or lc.hf_repo
    filename = args.filename or lc.hf_file
    dest_dir = args.dest_dir or app_cfg.paths.llm_ckpt_dir
    workers = args.workers if args.workers is not None else lc.download_workers
    ollama_tag = args.ollama_tag or lc.model

    gguf_path = download_hf_file_parallel(
        repo_id=repo_id,
        filename=filename,
        dest_dir=dest_dir,
        num_workers=workers,
    )
    if not args.skip_ollama_register:
        register_gguf_in_ollama(gguf_path, model_tag=ollama_tag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
