"""Low-memory reader for the TxGNN `full_graph_split1_eval.pkl` (M9).

The pickle is `{"prediction": {primekg_disease_id: {drugbank_id: float}}}` with about 136 million
entries (17,080 diseases x 7,957 drugs). A plain `pickle.load` needs roughly 100 bytes of RAM per
entry, so about 14 GiB at peak. That does not fit on a free Colab runtime (12.7 GB) or a 16 GB laptop.

This module reads only the diseases we need, in two steps, and never holds more than one
64 MiB chunk plus the wanted scores in memory:

1. One pass over the file with a regular expression finds where every disease's inner dict starts
   (an `EMPTY_DICT`, then a `MARK`, then the first drug key). The disease key is decoded from the
   bytes just before it.
2. For each wanted disease, `pickletools.genops` decodes only that inner dict.

The real file (checked on `TxGNNExplorer_v2`) is pickle protocol 4 with `numpy.float32` scores. The first
disease writes each `DB...` drug name as a string; every later disease refers back to those same strings
by memo index (`BINGET`). The reader therefore decodes the first disease first and records which memo
index holds which drug name, then uses that table for the others.

The reader is strict. It raises instead of returning partial data when the file does not look the way
it expects (no disease blocks found, or a disease with fewer drugs than the others, which would mean
the drug keys are shared pickle references that cannot be resolved without the full memo).
"""

from __future__ import annotations

import os
import pickletools
import re
import struct
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable

# Optional FRAME opcode (protocol 4+): b"\x95" + 8-byte length. It can fall between any two opcodes.
_GAP = rb"(?:\x95.{8})?"
# Optional memo write: BINPUT (q + 1 byte), LONG_BINPUT (r + 4 bytes) or MEMOIZE (protocol 4+).
_PUT = rb"(?:q.|r.{4}|\x94)?"

# EMPTY_DICT, put, MARK, then the first drug key: an inline "DB..." string (first disease) or a
# back-reference to one (BINGET = h + 1 byte, LONG_BINGET = j + 4 bytes; every later disease).
_FIRST_KEY = rb"(?:X[\x01-\x7f]\x00\x00\x00DB[A-Z0-9]|\x8c[\x01-\x7f]DB[A-Z0-9]|h.|j.{4})"
_TAIL = re.compile(rb"\}" + _GAP + _PUT + _GAP + rb"\(" + _GAP + _FIRST_KEY, re.DOTALL)
_AFTER_KEY = re.compile(rb"(?:\x95.{8})?(?:q.|r.{4}|\x94)?(?:\x95.{8})?\Z", re.DOTALL)

class _LayoutError(Exception):
    """The bytes are a valid pickle prefix but not the expected disease block layout."""


_STRING_OPS = {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE", "STRING", "BINSTRING", "SHORT_BINSTRING"}
_NOISE_OPS = {"BINPUT", "LONG_BINPUT", "MEMOIZE", "PUT", "FRAME"}
_MEMO_WRITE_OPS = {"BINPUT", "LONG_BINPUT", "MEMOIZE", "PUT"}
_MEMO_READ_OPS = {"BINGET", "LONG_BINGET", "GET"}
_DRUG_KEY = re.compile(r"^DB[A-Z0-9]+$")

DEFAULT_CHUNK_BYTES = 64 * 1024 * 1024
_OVERLAP_BYTES = 4096
_WINDOW_SIZES = (1024, 16 * 1024)  # bytes read before a hit to find the disease key; grouped ids can be hundreds of characters
_PARSE_SIZES = (2 * 1024 * 1024, 16 * 1024 * 1024, 128 * 1024 * 1024)


def _decode_key_before(window: bytes) -> tuple[str, int] | None:
    """Decode the disease-key string that ends `window`, allowing a memo write and FRAME opcodes after it.

    Returns `(key, offset_of_its_header_in_window)`, or None if no consistent string ends the window.
    A header is `X` + 4-byte little-endian length (any length) or `\\x8c` + 1-byte length (under 256).
    The text is found by walking back over printable characters until a header agrees with the length.
    """
    n = len(window)
    for tail_len in range(0, min(24, n) + 1):
        if _AFTER_KEY.match(window[n - tail_len :]) is None:
            continue
        id_end = n - tail_len
        s = id_end
        while s > 0 and 0x20 <= window[s - 1] <= 0x7E:
            s -= 1
            length = id_end - s
            if s >= 5 and window[s - 5] == 0x58 and int.from_bytes(window[s - 4 : s], "little") == length:
                return window[s:id_end].decode("ascii"), s - 5
            if s >= 2 and window[s - 2] == 0x8C and window[s - 1] == length:
                return window[s:id_end].decode("ascii"), s - 2
    return None


def find_disease_offsets(
    pkl_path: Path,
    *,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    progress: Callable[[str], None] | None = None,
) -> tuple[dict[str, int], dict[str, Any]]:
    """Return `({disease_id: byte offset of its key}, stats)` from one pass over the pickle."""
    size = os.path.getsize(pkl_path)
    offsets: dict[str, int] = {}
    duplicates = 0
    hits = 0
    next_report = 0
    with Path(pkl_path).open("rb") as scan, Path(pkl_path).open("rb") as peek:
        pos = 0
        while pos < size:
            scan.seek(pos)
            buf = scan.read(chunk_bytes + _OVERLAP_BYTES)
            last = pos + len(buf) >= size
            limit = len(buf) if last else chunk_bytes
            for match in _TAIL.finditer(buf):
                if match.start() >= limit:
                    break
                hits += 1
                abs_pos = pos + match.start()
                decoded = None
                for window_size in _WINDOW_SIZES:
                    start = max(0, abs_pos - window_size)
                    peek.seek(start)
                    decoded = _decode_key_before(peek.read(abs_pos - start))
                    if decoded is not None or start == 0:
                        break
                if decoded is None:
                    continue
                key, rel = decoded
                if key in offsets:
                    duplicates += 1
                    continue
                offsets[key] = start + rel
            pos += chunk_bytes
            if progress is not None and pos >= next_report:
                progress(f"scanned {min(pos, size) / 2**30:.2f} / {size / 2**30:.2f} GiB, {len(offsets):,} disease blocks found")
                next_report = pos + 512 * 1024 * 1024
    stats = {
        "file_bytes": size,
        "tail_hits": hits,
        "disease_blocks": len(offsets),
        "duplicate_disease_keys": duplicates,
    }
    return offsets, stats


def decode_block(
    buf: bytes,
    memo_map: dict[int, str] | None = None,
    memo_start: int | None = None,
) -> tuple[str | None, dict[str, float], bool]:
    """Decode one `key -> {drug: float}` block that starts at a disease key.

    Returns `(disease_id, scores, complete)`. `complete` is False if `buf` ended before the inner
    dict finished, so the caller can retry with a bigger buffer.

    `memo_map` maps pickle memo indexes to drug ids so that back-references to a drug name can be
    resolved. Pass `memo_start` (the number of MEMOIZE opcodes that come before this block in the file)
    to fill the map from this block, which must be the first disease. Leave it None to only read the map.
    """
    if memo_map is None:
        memo_map = {}
    priming = memo_start is not None
    counter = memo_start or 0
    last_str: str | None = None  # a string opcode whose memo write has not been seen yet
    disease: str | None = None
    scores: dict[str, float] = {}
    state = "key"
    pending: str | None = None
    try:
        for op, arg, _pos in pickletools.genops(buf):
            name = op.name
            # Memo bookkeeping: which memo index holds which drug name.
            if name in _STRING_OPS and isinstance(arg, str):
                last_str = arg
            elif name in _MEMO_WRITE_OPS:
                index = counter if name == "MEMOIZE" else arg
                if priming and last_str is not None and _DRUG_KEY.match(last_str):
                    memo_map[int(index)] = last_str
                if name == "MEMOIZE":
                    counter += 1
                last_str = None
            elif name != "FRAME":
                last_str = None

            if state == "key":
                if name in _STRING_OPS and isinstance(arg, str):
                    disease, state = arg, "dict"
                else:
                    raise _LayoutError(f"expected a disease key string, got {name}")
            elif state == "dict":
                if name in _NOISE_OPS:
                    continue
                if name != "EMPTY_DICT":
                    raise _LayoutError(f"expected EMPTY_DICT after the disease key, got {name}")
                state = "mark"
            elif state == "mark":
                if name in _NOISE_OPS:
                    continue
                if name != "MARK":
                    raise _LayoutError(f"expected MARK after EMPTY_DICT, got {name}")
                state = "batch"
            elif state == "batch":
                if name == "SETITEMS":
                    state, pending = "after", None
                elif name in _STRING_OPS and isinstance(arg, str):
                    pending = arg if _DRUG_KEY.match(arg) else pending
                elif name in _MEMO_READ_OPS:
                    ref = memo_map.get(arg)  # None for the scalar function, dtype, etc.
                    if ref is not None:
                        pending = ref
                elif pending is not None and name in ("BINFLOAT", "FLOAT"):
                    scores[pending] = float(arg)
                    pending = None
                elif pending is not None and name in ("SHORT_BINBYTES", "BINBYTES") and len(arg) in (4, 8):
                    scores[pending] = struct.unpack("<f" if len(arg) == 4 else "<d", arg)[0]
                    pending = None
            else:  # "after": a finished batch is followed by another MARK, or the dict is over
                if name in _NOISE_OPS:
                    continue
                if name == "MARK":
                    state = "batch"
                else:
                    return disease, scores, True
    except _LayoutError as exc:
        raise RuntimeError(f"Unexpected pickle layout while decoding {disease!r}: {exc}") from exc
    except (ValueError, struct.error):
        # genops raises ValueError when the buffer ends in the middle of an opcode or before STOP.
        return disease, scores, False
    return disease, scores, False


def count_memoize_before(pkl_path: Path, offset: int) -> int:
    """Count the MEMOIZE opcodes in the first `offset` bytes (protocol 4 numbers memo slots by counting)."""
    with Path(pkl_path).open("rb") as fh:
        head = fh.read(offset)
    count = 0
    try:
        for op, _arg, _pos in pickletools.genops(head):
            if op.name == "MEMOIZE":
                count += 1
    except ValueError:
        pass  # a prefix always ends before STOP
    return count


def read_disease(
    pkl_path: Path,
    offset: int,
    expected_key: str,
    memo_map: dict[int, str] | None = None,
    memo_start: int | None = None,
) -> dict[str, float]:
    """Decode the inner dict whose disease key starts at `offset`, growing the read buffer if needed."""
    with Path(pkl_path).open("rb") as fh:
        for size in _PARSE_SIZES:
            fh.seek(offset)
            buf = fh.read(size)
            disease, scores, complete = decode_block(buf, memo_map, memo_start)
            if disease != expected_key:
                raise RuntimeError(f"Decoded key {disease!r} at byte {offset}, expected {expected_key!r}.")
            if complete or len(buf) < size:
                if not complete:
                    raise RuntimeError(f"Disease {expected_key!r} at byte {offset} ran to the end of the file.")
                return scores
    raise RuntimeError(f"Disease {expected_key!r} at byte {offset} is larger than {_PARSE_SIZES[-1]} bytes.")


def describe_head(pkl_path: Path, n_ops: int = 60, head_bytes: int = 256 * 1024) -> str:
    """Return the first opcodes of the pickle as text. Used when the reader cannot make sense of the file."""
    with Path(pkl_path).open("rb") as fh:
        head = fh.read(head_bytes)
    lines: list[str] = []
    try:
        for op, arg, pos in pickletools.genops(head):
            text = repr(arg)
            lines.append(f"{pos:>8} {op.name:<18} {text[:60]}")
            if len(lines) >= n_ops:
                break
    except ValueError as exc:
        lines.append(f"(stopped: {exc})")
    return "\n".join(lines)


def load_prediction_subset(
    pkl_path: Path | str,
    wanted: Iterable[str],
    *,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    progress: Callable[[str], None] | None = None,
    strict: bool = True,
) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    """Return `({disease_id: {drug_id: score}} for the wanted diseases found, stats)`.

    The result has the same shape as `payload["prediction"]` restricted to the wanted diseases, so it
    can be passed straight to `export_txgnn_predictions`.
    """
    path = Path(pkl_path)
    wanted_set = set(wanted)
    offsets, stats = find_disease_offsets(path, chunk_bytes=chunk_bytes, progress=progress)
    if not offsets:
        raise RuntimeError(
            "No disease blocks found in the pickle, so its layout is not the expected "
            "{'prediction': {disease: {drug: float}}}. First opcodes of the file:\n" + describe_head(path)
        )

    # The first disease in the file holds the drug-name strings that all later diseases refer back to.
    first_key = min(offsets, key=offsets.__getitem__)
    memo_map: dict[int, str] = {}
    first_scores = read_disease(
        path, offsets[first_key], first_key, memo_map=memo_map, memo_start=count_memoize_before(path, offsets[first_key])
    )

    found = [key for key in offsets if key in wanted_set]
    preds: dict[str, dict[str, float]] = {}
    for i, key in enumerate(sorted(found, key=lambda k: offsets[k]), start=1):
        preds[key] = first_scores if key == first_key else read_disease(path, offsets[key], key, memo_map=memo_map)
        if progress is not None and (i % 25 == 0 or i == len(found)):
            progress(f"decoded {i}/{len(found)} wanted diseases")

    counts = Counter(len(v) for v in preds.values())
    mode_count = counts.most_common(1)[0][0] if counts else 0
    if wanted_set and not preds:
        raise RuntimeError(
            f"None of the {len(wanted_set)} wanted diseases were found among the {len(offsets):,} disease blocks "
            f"({stats['tail_hits']:,} candidate positions). First opcodes of the file:\n" + describe_head(path)
        )
    if preds and mode_count == 0:
        raise RuntimeError(
            f"Found {len(preds)} wanted diseases but decoded no scores from them. The drug names are probably "
            f"back-references to strings stored somewhere other than the first disease ({len(memo_map)} resolved)."
        )
    short = {k: len(v) for k, v in preds.items() if len(v) != mode_count}
    if strict and short:
        sample = dict(list(short.items())[:5])
        raise RuntimeError(
            f"{len(short)} of {len(preds)} diseases have a different drug count than the usual {mode_count} "
            f"(for example {sample}). Some drug names may not have been resolved."
        )
    stats.update(
        {
            "wanted": len(wanted_set),
            "wanted_found": len(preds),
            "wanted_missing": len(wanted_set) - len(preds),
            "drugs_per_disease": mode_count,
            "drug_names_resolved": len(memo_map),
        }
    )
    return preds, stats


def _print_progress(message: str) -> None:
    print(f"[txgnn-stream] {message}", file=sys.stderr, flush=True)


__all__ = [
    "count_memoize_before",
    "decode_block",
    "describe_head",
    "find_disease_offsets",
    "load_prediction_subset",
    "read_disease",
]
