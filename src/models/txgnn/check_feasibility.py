"""M2a feasibility & PrimeKG <-> OptimusKG v3.2 coverage audit for TxGNN.

Performs three checks without requiring legacy DGL 0.5.2:
1. Fetches official `TxGNNExplorer_v2.zip` metadata (`config.pkl`, `name_mapping.pkl`,
   `drug_id.pkl`) via HTTP Range requests from the official Google Drive release
   (`1fxTFkjo2jvmz9k6vesDbCeucQjGRojLj`).
2. Streams and parses one complete example disease's 7,957 drug prediction logits from
   `TxGNNExplorer/full_graph_split1_eval.pkl` to verify finite end-to-end drug scores.
3. Downloads OptimusKG v3.2 per-type tables (`nodes/disease.parquet`, `nodes/drug.parquet`,
   `edges/drug_disease.parquet`, ~35.5 MiB total) and computes exact ID + name coverage
   across all drugs, all diseases, and the 396 study-eligible diseases.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import pickletools
import re
import struct
import zlib
from pathlib import Path
from typing import Any

import polars as pl
import requests

TXGNN_EXPLORER_GDRIVE_ID = "1fxTFkjo2jvmz9k6vesDbCeucQjGRojLj"
TXGNN_SEEDS_GDRIVE_ID = "1BPHKejmUpERhLTY4negB4e6ZLmoE7dwq"
OPTIMUSKG_DOI = "doi:10.7910/DVN/IYNGEV"
DATAVERSE_SERVER = "https://dataverse.harvard.edu"
BROWSER_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"

_DRUGBANK_RE = re.compile(r"\b(DB\d{5})\b", re.IGNORECASE)
_MONDO_RE = re.compile(r"MONDO[:_](\d+)", re.IGNORECASE)


def normalize_name(name: str | None) -> str:
    """Lowercase, strip punctuation/extra whitespace for conservative exact-name matching."""
    if not name:
        return ""
    cleaned = re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()
    return re.sub(r"\s+", " ", cleaned)


def expand_primekg_disease_id(raw_id: str) -> set[str]:
    """Expand a PrimeKG disease ID (including underscore-grouped MONDO IDs) to MONDO CURIEs.

    PrimeKG represents grouped diseases as underscore-joined numeric MONDO codes
    (e.g., `'8099_12497_12498'` or `'1.0'`), which correspond to OptimusKG CURIEs
    `'MONDO_0008099'`, `'MONDO_0012497'`, `'MONDO_0012498'`, `'MONDO_0000001'`.
    """
    out: set[str] = set()
    for part in str(raw_id).strip().split("_"):
        tok = part.strip()
        if not tok:
            continue
        m = _MONDO_RE.search(tok)
        if m:
            out.add(f"MONDO_{int(m.group(1)):07d}")
            continue
        if tok.endswith(".0"):
            tok = tok[:-2]
        if tok.isdigit():
            out.add(f"MONDO_{int(tok):07d}")
    return out


def extract_drugbank_ids_from_props(node_id: str, props: dict[str, Any]) -> set[str]:
    """Extract all DrugBank IDs (`DB#####`) from an OptimusKG DRG node ID and JSON properties."""
    found: set[str] = set()
    for m in _DRUGBANK_RE.findall(node_id or ""):
        found.add(m.upper())

    for field in ("accession_numbers", "source_ids", "xrefs", "synonyms"):
        val = props.get(field)
        if val is None:
            continue
        text = json.dumps(val) if not isinstance(val, str) else val
        for m in _DRUGBANK_RE.findall(text):
            found.add(m.upper())
    return found


def extract_mondo_ids_from_props(node_id: str, props: dict[str, Any]) -> set[str]:
    """Extract canonical `MONDO_#######` CURIEs from an OptimusKG DIS node."""
    found: set[str] = set()
    for digits in _MONDO_RE.findall(node_id or ""):
        found.add(f"MONDO_{int(digits):07d}")

    for field in ("code", "concept_ids", "xrefs"):
        val = props.get(field)
        if val is None:
            continue
        text = json.dumps(val) if not isinstance(val, str) else val
        for digits in _MONDO_RE.findall(text):
            found.add(f"MONDO_{int(digits):07d}")
    return found


def parse_zip_central_directory(tail_bytes: bytes) -> dict[str, tuple[int, int, int, int]]:
    """Parse central directory entries `(method, comp_size, uncomp_size, local_offset)` from ZIP tail."""
    entries: dict[str, tuple[int, int, int, int]] = {}
    pos = 0
    sig = b"PK\x01\x02"
    while True:
        idx = tail_bytes.find(sig, pos)
        if idx == -1 or idx + 46 > len(tail_bytes):
            break
        (method,) = struct.unpack_from("<H", tail_bytes, idx + 10)
        comp_size, uncomp_size, fn_len, _extra_len, _comment_len = struct.unpack_from(
            "<IIHHH", tail_bytes, idx + 20
        )
        (local_hdr_off,) = struct.unpack_from("<I", tail_bytes, idx + 42)
        fname = tail_bytes[idx + 46 : idx + 46 + fn_len].decode("utf-8", errors="replace")
        entries[fname] = (method, comp_size, uncomp_size, local_hdr_off)
        pos = idx + 46
    return entries


def fetch_remote_zip_member(
    session: requests.Session,
    url: str,
    entry: tuple[int, int, int, int],
    max_comp_bytes: int | None = None,
) -> bytes:
    """Download and decompress a member (or prefix of a member) from a remote ZIP via HTTP Range."""
    method, comp_size, _uncomp_size, off = entry
    fetch_comp = comp_size if max_comp_bytes is None else min(comp_size, max_comp_bytes)
    end = off + 30 + 512 + fetch_comp
    resp = session.get(url, headers={"Range": f"bytes={off}-{end}"}, timeout=60)
    resp.raise_for_status()
    buf = resp.content
    if buf[:4] != b"PK\x03\x04":
        raise RuntimeError(f"Expected ZIP local file header PK\\x03\\x04 at offset {off}")
    l_fn_len, l_extra_len = struct.unpack_from("<HH", buf, 26)
    data_start = 30 + l_fn_len + l_extra_len
    payload = buf[data_start : data_start + fetch_comp]
    if method == 0:
        return payload
    if method == 8:
        if max_comp_bytes is None:
            return zlib.decompress(payload, -zlib.MAX_WBITS)
        decomp = zlib.decompressobj(-zlib.MAX_WBITS)
        return decomp.decompress(payload)
    raise ValueError(f"Unsupported ZIP compression method: {method}")


def extract_first_disease_scores_from_pickle_prefix(raw_pickle_prefix: bytes) -> tuple[str, dict[str, float]]:
    """Extract the first disease's `{drug_id: float_logit}` predictions from a pickle stream prefix.

    Uses `pickletools.genops` on the decompressed prefix of `full_graph_split1_eval.pkl`
    so we can verify real model scores for 1 example disease (all 7,957 DrugBank drugs)
    in <1 MB without loading a 3.83 GB pickle into RAM.
    """
    disease_id: str | None = None
    scores: dict[str, float] = {}
    last_drug_id: str | None = None
    seen_prediction_key = False

    try:
        for opcode, arg, _pos in pickletools.genops(raw_pickle_prefix):
            if isinstance(arg, str):
                if arg == "prediction":
                    seen_prediction_key = True
                elif seen_prediction_key and disease_id is None:
                    disease_id = arg
                elif _DRUGBANK_RE.fullmatch(arg):
                    last_drug_id = arg.upper()
                elif (
                    disease_id is not None
                    and len(scores) >= 7900
                    and arg != disease_id
                    and not _DRUGBANK_RE.fullmatch(arg)
                    and arg not in ("numpy.core.multiarray", "numpy._core.multiarray", "scalar", "dtype", "f8", "f4")
                ):
                    # Reached the next disease key after reading all ~7,957 drugs
                    break
            elif last_drug_id is not None:
                if opcode.name in ("BINFLOAT",) and isinstance(arg, float):
                    scores[last_drug_id] = float(arg)
                    last_drug_id = None
                elif opcode.name in ("SHORT_BINBYTES", "BINBYTES") and isinstance(arg, (bytes, bytearray)):
                    if len(arg) == 4:
                        (val,) = struct.unpack("<f", arg)
                        scores[last_drug_id] = float(val)
                        last_drug_id = None
                    elif len(arg) == 8:
                        (val,) = struct.unpack("<d", arg)
                        scores[last_drug_id] = float(val)
                        last_drug_id = None
    except (ValueError, EOFError, struct.error):
        # Expected when reaching the end of the truncated prefix
        pass

    if disease_id is None or not scores:
        raise RuntimeError("Failed to parse first disease scores from pickle prefix.")
    return disease_id, scores


def ensure_optimuskg_parquets(cache_dir: Path, session: requests.Session) -> dict[str, Path]:
    """Download `nodes/disease.parquet`, `nodes/drug.parquet`, and `edges/drug_disease.parquet` if missing."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    needed = ("nodes/disease.parquet", "nodes/drug.parquet", "edges/drug_disease.parquet")
    out: dict[str, Path] = {}

    missing = [rel for rel in needed if not (cache_dir / rel).exists()]
    if missing:
        meta_resp = session.get(
            f"{DATAVERSE_SERVER}/api/datasets/:persistentId/",
            params={"persistentId": OPTIMUSKG_DOI},
            timeout=60,
        )
        meta_resp.raise_for_status()
        files = meta_resp.json()["data"]["latestVersion"]["files"]
        id_by_rel: dict[str, int] = {}
        for raw in files:
            df = raw["dataFile"]
            dlabel = raw.get("directoryLabel") or ""
            rel = f"{dlabel}/{df['filename']}" if dlabel else df["filename"]
            id_by_rel[rel] = int(df["id"])

        for rel in missing:
            fid = id_by_rel[rel]
            dest = cache_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".parquet.part")
            file_url = f"{DATAVERSE_SERVER}/api/access/datafile/{fid}"

            for attempt in range(5):
                existing = tmp.stat().st_size if tmp.exists() else 0
                req_headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
                try:
                    with session.get(file_url, headers=req_headers, stream=True, timeout=(30, 120)) as r:
                        if existing > 0 and r.status_code == 200:
                            # Server ignored Range; restart cleanly
                            existing = 0
                        r.raise_for_status()
                        mode = "ab" if (existing > 0 and r.status_code == 206) else "wb"
                        with open(tmp, mode) as fh:
                            for chunk in r.iter_content(chunk_size=1 << 18):
                                if chunk:
                                    fh.write(chunk)
                    tmp.replace(dest)
                    break
                except (requests.RequestException, TimeoutError):
                    if attempt == 4:
                        raise

    for rel in needed:
        out[rel] = cache_dir / rel
    return out


def _coerce_props(raw_props: Any) -> dict[str, Any]:
    """Accept either a JSON string (LCC parquet) or a dict/Struct (per-type parquet)."""
    if not raw_props:
        return {}
    if isinstance(raw_props, dict):
        return raw_props
    if isinstance(raw_props, str):
        return json.loads(raw_props)
    return dict(raw_props)


def compute_primekg_optimuskg_coverage(
    name_mapping: dict[str, dict[Any, str]],
    dis_df: pl.DataFrame,
    drg_df: pl.DataFrame,
    drg_dis_df: pl.DataFrame,
) -> dict[str, Any]:
    """Compute exact ID and name coverage between TxGNN (PrimeKG) and OptimusKG v3.2."""
    id2name_drug: dict[str, str] = name_mapping["id2name_drug"]
    id2name_disease: dict[str, str] = name_mapping["id2name_disease"]

    prime_drugbank_ids = {str(k).upper() for k in id2name_drug}
    prime_drug_names = {normalize_name(v) for v in id2name_drug.values() if normalize_name(v)}

    prime_mondo_ids: set[str] = set()
    for raw_dis_id in id2name_disease:
        prime_mondo_ids.update(expand_primekg_disease_id(str(raw_dis_id)))
    prime_disease_names = {normalize_name(v) for v in id2name_disease.values() if normalize_name(v)}

    # Identify active drugs and eligible diseases from DRG-DIS
    ind_dis = set(drg_dis_df.filter(pl.col("relation") == "INDICATION")["to"].to_list())
    con_dis = set(drg_dis_df.filter(pl.col("relation") == "CONTRAINDICATION")["to"].to_list())
    eligible_396 = ind_dis & con_dis
    drg_in_drg_dis = set(drg_dis_df["from"].to_list())

    # 1. Drug coverage (drop heavy mol_file_base64 / mol_image_base64 fields if Struct)
    drg_total = drg_df.height
    drg_id_matched = 0
    drg_name_only_matched = 0
    active_drg_total = 0
    active_drg_matched = 0
    approved_drg_total = 0
    approved_drg_matched = 0

    if isinstance(drg_df.schema["properties"], pl.Struct):
        drg_iter_df = drg_df.select(
            [
                "id",
                pl.col("properties").struct.field("name").alias("name"),
                pl.col("properties").struct.field("synonyms").alias("synonyms"),
                pl.col("properties").struct.field("trade_names").alias("trade_names"),
                pl.col("properties").struct.field("accession_numbers").alias("accession_numbers"),
                pl.col("properties").struct.field("source_ids").alias("source_ids"),
                pl.col("properties").struct.field("is_approved").alias("is_approved"),
            ]
        )
        drg_rows = (
            (
                r[0],
                {
                    "name": r[1],
                    "synonyms": r[2],
                    "trade_names": r[3],
                    "accession_numbers": r[4],
                    "source_ids": r[5],
                    "is_approved": r[6],
                },
            )
            for r in drg_iter_df.iter_rows()
        )
    else:
        drg_rows = ((r[0], _coerce_props(r[1])) for r in drg_df.select(["id", "properties"]).iter_rows())

    for nid, props in drg_rows:
        dbs = extract_drugbank_ids_from_props(nid, props)
        by_id = bool(dbs & prime_drugbank_ids)

        by_name = False
        if not by_id:
            cand_names: list[Any] = [props.get("name")]
            for list_field in ("synonyms", "trade_names"):
                vals = props.get(list_field)
                if isinstance(vals, list):
                    cand_names.extend(vals)
            by_name = any(normalize_name(n) in prime_drug_names for n in cand_names if isinstance(n, str))

        matched = by_id or by_name
        if by_id:
            drg_id_matched += 1
        elif by_name:
            drg_name_only_matched += 1

        if nid in drg_in_drg_dis:
            active_drg_total += 1
            if matched:
                active_drg_matched += 1
        if props.get("is_approved") is True:
            approved_drg_total += 1
            if matched:
                approved_drg_matched += 1

    # 2. Disease coverage
    dis_total = dis_df.height
    dis_id_matched = 0
    dis_name_only_matched = 0
    elig_id_matched = 0
    elig_name_only_matched = 0

    for row in dis_df.select(["id", "properties"]).iter_rows():
        nid = row[0]
        props = _coerce_props(row[1])
        mondos = extract_mondo_ids_from_props(nid, props)
        by_id = bool(mondos & prime_mondo_ids)

        by_name = False
        if not by_id:
            cand_names = [props.get("name")]
            for syn_field in ("exact_synonyms", "concept_names"):
                vals = props.get(syn_field)
                if isinstance(vals, list):
                    cand_names.extend(vals)
            by_name = any(normalize_name(n) in prime_disease_names for n in cand_names if isinstance(n, str))

        if by_id:
            dis_id_matched += 1
        elif by_name:
            dis_name_only_matched += 1

        if nid in eligible_396:
            if by_id:
                elig_id_matched += 1
            elif by_name:
                elig_name_only_matched += 1

    drg_any = drg_id_matched + drg_name_only_matched
    dis_any = dis_id_matched + dis_name_only_matched
    elig_any = elig_id_matched + elig_name_only_matched

    return {
        "primekg_totals": {
            "drugs": len(id2name_drug),
            "disease_groups": len(id2name_disease),
            "expanded_mondo_ids": len(prime_mondo_ids),
        },
        "optimuskg_drugs": {
            "total": drg_total,
            "matched_by_drugbank_id": drg_id_matched,
            "matched_by_name_or_synonym_only": drg_name_only_matched,
            "matched_total": drg_any,
            "coverage_all_drg_pct": round(100.0 * drg_any / max(drg_total, 1), 2),
            "drg_in_drg_dis_total": active_drg_total,
            "drg_in_drg_dis_matched": active_drg_matched,
            "coverage_drg_dis_drugs_pct": round(100.0 * active_drg_matched / max(active_drg_total, 1), 2),
            "approved_drg_total": approved_drg_total,
            "approved_drg_matched": approved_drg_matched,
            "coverage_approved_drg_pct": round(100.0 * approved_drg_matched / max(approved_drg_total, 1), 2),
        },
        "optimuskg_diseases": {
            "total": dis_total,
            "matched_by_mondo_id": dis_id_matched,
            "matched_by_name_or_synonym_only": dis_name_only_matched,
            "matched_total": dis_any,
            "coverage_all_dis_pct": round(100.0 * dis_any / max(dis_total, 1), 2),
            "eligible_ind_and_con_total": len(eligible_396),
            "eligible_matched_by_mondo_id": elig_id_matched,
            "eligible_matched_by_name_only": elig_name_only_matched,
            "eligible_matched_total": elig_any,
            "coverage_eligible_396_pct": round(100.0 * elig_any / max(len(eligible_396), 1), 2),
        },
    }


def run_m2a_audit(raw_dir: Path, out_json: Path | None = None) -> dict[str, Any]:
    """Execute the full M2a TxGNN feasibility and coverage audit."""
    session = requests.Session()
    session.headers.update({"User-Agent": BROWSER_UA})

    zip_url = f"https://drive.usercontent.google.com/download?id={TXGNN_EXPLORER_GDRIVE_ID}&export=download&confirm=t"
    tail_resp = session.get(zip_url, headers={"Range": "bytes=-131072"}, timeout=30)
    tail_resp.raise_for_status()
    total_zip_bytes = int(tail_resp.headers["Content-Range"].split("/")[1])
    entries = parse_zip_central_directory(tail_resp.content)

    tx_cache = raw_dir / "txgnn"
    tx_cache.mkdir(parents=True, exist_ok=True)

    config_bytes = fetch_remote_zip_member(session, zip_url, entries["TxGNNExplorer/config.pkl"])
    (tx_cache / "config.pkl").write_bytes(config_bytes)
    config = pickle.loads(config_bytes)

    nm_path = tx_cache / "name_mapping.pkl"
    if nm_path.exists():
        name_mapping = pickle.loads(nm_path.read_bytes())
    else:
        nm_bytes = fetch_remote_zip_member(session, zip_url, entries["TxGNNExplorer/name_mapping.pkl"])
        nm_path.write_bytes(nm_bytes)
        name_mapping = pickle.loads(nm_bytes)

    # Stream ~512 KB compressed prefix of full_graph_split1_eval.pkl to verify 1 example disease's 7,957 scores
    eval_prefix = fetch_remote_zip_member(
        session,
        zip_url,
        entries["TxGNNExplorer/full_graph_split1_eval.pkl"],
        max_comp_bytes=524_288,
    )
    ex_dis_id, ex_scores = extract_first_disease_scores_from_pickle_prefix(eval_prefix)
    ex_dis_name = name_mapping["id2name_disease"].get(ex_dis_id, "unknown")
    id2name_drug = name_mapping["id2name_drug"]

    finite_vals = [v for v in ex_scores.values() if math.isfinite(v)]
    top5 = sorted(ex_scores.items(), key=lambda kv: kv[1], reverse=True)[:5]
    top5_formatted = [
        {
            "drugbank_id": db_id,
            "drug_name": id2name_drug.get(db_id, ""),
            "logit": round(logit, 4),
            "prob_sigmoid": round(1.0 / (1.0 + math.exp(-logit)), 4),
        }
        for db_id, logit in top5
    ]

    # Download lightweight OptimusKG per-type parquets (~35.5 MiB) and compute exact coverage
    parquets = ensure_optimuskg_parquets(raw_dir / "optimuskg_v3_2", session)
    dis_df = pl.read_parquet(parquets["nodes/disease.parquet"])
    drg_df = pl.read_parquet(parquets["nodes/drug.parquet"])
    drg_dis_df = pl.read_parquet(parquets["edges/drug_disease.parquet"])

    coverage = compute_primekg_optimuskg_coverage(name_mapping, dis_df, drg_df, drg_dis_df)

    report: dict[str, Any] = {
        "official_repo": "https://github.com/mims-harvard/TxGNN",
        "explorer_archive": {
            "gdrive_id": TXGNN_EXPLORER_GDRIVE_ID,
            "filename": "TxGNNExplorer_v2.zip",
            "total_size_gib": round(total_zip_bytes / (1024**3), 3),
            "config": config,
            "eval_pickle_compressed_mib": round(entries["TxGNNExplorer/full_graph_split1_eval.pkl"][1] / (1024**2), 2),
            "eval_pickle_uncompressed_mib": round(entries["TxGNNExplorer/full_graph_split1_eval.pkl"][2] / (1024**2), 2),
        },
        "example_disease_check": {
            "primekg_disease_id": ex_dis_id,
            "expanded_mondo_ids": sorted(expand_primekg_disease_id(ex_dis_id)),
            "disease_name": ex_dis_name,
            "n_drugs_scored": len(ex_scores),
            "all_finite": len(finite_vals) == len(ex_scores),
            "min_logit": round(min(finite_vals), 4),
            "max_logit": round(max(finite_vals), 4),
            "top_5_predicted_drugs": top5_formatted,
        },
        "coverage": coverage,
        "verdict": {
            "live_dgl_checkpoints_all_seeds": "NO-GO (upstream TxGNN.save_model omits random xavier G.ndata['inp'] causing 0.437->0.032 AUPRC collapse in Issues #25/#29; pins legacy Python 3.8 + DGL 0.5.2 pre-Ampere CUDA 10.2 with broken data.dgl.ai SSL)",
            "txgnn_explorer_full_graph_release": "CONDITIONAL GO (authors' official full_graph_split1_eval.pkl provides exact n_hid=512 scores across 17,080 diseases x 7,957 DrugBank drugs with zero DGL dependency; must report PrimeKG pretraining leakage caveat per M9)",
        },
    }

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M2a TxGNN feasibility and PrimeKG<->OptimusKG coverage audit.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-json", type=Path, default=Path("results/m2a_txgnn_feasibility.json"))
    args = parser.parse_args()

    report = run_m2a_audit(raw_dir=args.raw_dir, out_json=args.out_json)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
