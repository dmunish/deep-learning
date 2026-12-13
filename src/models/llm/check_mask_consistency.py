"""DEC-015 consistency check: does ``serialize.py`` print what ``check_phenotype_path_leak`` counts?

The leak checker counts, per ``(disease, drug)`` pair, whether a ``drug --[CONTRAINDICATION]--> phenotype
<--[PHENOTYPE_PRESENT]-- disease`` path exists (``has_path``) and whether one is left once the exact-name
paths are dropped (``path_after_mask``). The serializer is what the model actually reads. These are two
separate implementations of one join, so this script runs the real serializer over every flagged pair and
compares:

- ``has_path``        must equal "the unmasked Signed context has such a line".
- ``path_after_mask`` must equal "the masked Signed context has such a line".

It also reports how many of the contexts the model sees (default ``max_paths`` / ``max_chars``) the mask
changes or empties, per label group, so the paper can say whom the mask touches. Exit code 1 on any mismatch.

Example::

    python -m src.models.llm.check_mask_consistency --train-subgraph data/train_subgraph \\
        --flags data/phenotype_path_flags_v1.parquet --out-json results/dec015_mask_effect.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Sequence

import polars as pl

from src.config import add_config_arg, get_config, load_config
from src.data.io import add_data_dir_arg, load_edges, load_nodes, resolve_data_paths
from src.models.llm.serialize import KGContextSerializer

_UNCAPPED = {"max_paths": 10**9, "max_chars": 10**9}


def compare(
    flags_df: pl.DataFrame,
    serializer: KGContextSerializer,
    *,
    relation: str = "CONTRAINDICATION",
    max_paths: int = 20,
    max_chars: int = 3000,
) -> dict[str, Any]:
    """Compare leak-checker flags with the serializer's masked and unmasked Signed contexts."""
    pattern = re.compile(rf"--\[{re.escape(relation)}\]--> .* <--\[PHENOTYPE_PRESENT\]--")

    def has_line(text: str) -> bool:
        return any(pattern.search(line) for line in text.splitlines())

    per_group: dict[str, dict[str, int]] = {}
    mismatch_has_path = mismatch_after_mask = 0
    for row in flags_df.iter_rows(named=True):
        drug, disease = row["drug_id"], row["disease_id"]
        full_open = serializer.serialize_context(
            drug, disease, "signed", **_UNCAPPED, mask_exact_name_phenotype=False
        )
        shown_open = serializer.serialize_context(
            drug,
            disease,
            "signed",
            max_paths=max_paths,
            max_chars=max_chars,
            mask_exact_name_phenotype=False,
        )
        full_masked = serializer.serialize_context(
            drug, disease, "signed", **_UNCAPPED, mask_exact_name_phenotype=True
        )
        shown_masked = serializer.serialize_context(
            drug,
            disease,
            "signed",
            max_paths=max_paths,
            max_chars=max_chars,
            mask_exact_name_phenotype=True,
        )

        open_line, masked_line = has_line(full_open), has_line(full_masked)
        mismatch_has_path += int(bool(row["has_path"]) != open_line)
        mismatch_after_mask += int(bool(row["path_after_mask"]) != masked_line)

        g = per_group.setdefault(
            str(row["group"]),
            {
                "n_pairs": 0,
                "signed_context_has_path_unmasked": 0,
                "signed_context_has_path_masked": 0,
                "shown_context_changed_by_mask": 0,
                "shown_context_emptied_by_mask": 0,
            },
        )
        g["n_pairs"] += 1
        g["signed_context_has_path_unmasked"] += int(open_line)
        g["signed_context_has_path_masked"] += int(masked_line)
        g["shown_context_changed_by_mask"] += int(shown_open != shown_masked)
        g["shown_context_emptied_by_mask"] += int(shown_open != "" and shown_masked == "")

    return {
        "relation": relation,
        "n_pairs": flags_df.height,
        "mismatch_has_path": mismatch_has_path,
        "mismatch_path_after_mask": mismatch_after_mask,
        "by_label_group": per_group,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_config_arg(p)
    add_data_dir_arg(p)
    p.add_argument("--train-subgraph", type=Path, default=None)
    p.add_argument("--flags", type=Path, default=None)
    p.add_argument("--relation", default=None)
    p.add_argument("--out-json", type=Path, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    app_cfg = load_config(args.config) if args.config else get_config()
    lc = app_cfg.models.llm
    relation = args.relation or app_cfg.data.phenotype_leak.relation
    out_json = args.out_json or (app_cfg.paths.results_dir / "dec015_mask_effect.json")
    paths = resolve_data_paths(args.data_dir, config=app_cfg)
    nodes_path = (args.train_subgraph / "nodes.parquet") if args.train_subgraph is not None else paths.train_nodes
    edges_path = (args.train_subgraph / "edges.parquet") if args.train_subgraph is not None else paths.train_edges
    flags_path = args.flags or (paths.base_dir / "phenotype_path_flags_v1.parquet")
    nodes = load_nodes(nodes_path, config=app_cfg, columns=["id", "label", "properties"])
    edges = load_edges(edges_path, config=app_cfg, columns=["from", "to", "label", "relation", "properties"])
    serializer = KGContextSerializer(
        nodes,
        edges,
        seed=lc.seed,
        include_drg_phe_contra=lc.include_drg_phe_contra,
        include_drg_drg=lc.include_drg_drg,
        mask_exact_name_phenotype=lc.mask_exact_name_phenotype,
    )
    result = compare(
        pl.read_parquet(flags_path),
        serializer,
        relation=relation,
        max_paths=lc.max_paths,
        max_chars=lc.max_chars,
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for group, s in result["by_label_group"].items():
        print(
            f"{group:10s} pairs={s['n_pairs']:6d} path_unmasked={s['signed_context_has_path_unmasked']:5d} "
            f"path_masked={s['signed_context_has_path_masked']:5d} changed={s['shown_context_changed_by_mask']:5d} "
            f"emptied={s['shown_context_emptied_by_mask']:3d}"
        )
    bad = result["mismatch_has_path"] + result["mismatch_path_after_mask"]
    print(f"mismatches vs leak checker: has_path={result['mismatch_has_path']} path_after_mask={result['mismatch_path_after_mask']}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
