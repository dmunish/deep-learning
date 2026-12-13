"""Central configuration loader backed by repository-root ``config.yaml``.

Precedence for locating ``config.yaml``:
1. Explicit ``config_path`` argument (or ``--config`` CLI flag).
2. ``$CURE_CONFIG`` environment variable.
3. ``<repo_root>/config.yaml`` (or ``./config.yaml``).
If no file exists, safe built-in defaults matching ``config.yaml`` are returned.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import yaml

ENV_CONFIG_PATH = "CURE_CONFIG"
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = DEFAULT_REPO_ROOT / "config.yaml"


@dataclass(frozen=True)
class PathsConfig:
    data_dir: Path = Path("data")
    raw_dir: Path = Path("data/raw")
    interim_dir: Path = Path("data/interim")
    processed_dir: Path = Path("data/processed")
    external_dir: Path = Path("data/external")
    results_dir: Path = Path("results")
    figures_dir: Path = Path("results/figures")
    reports_dir: Path = Path("reports")
    models_dir: Path = Path("models")
    docs_dir: Path = Path("docs")
    kge_ckpt_dir: Path = Path("data/ckpt/kge")
    llm_ckpt_dir: Path = Path("data/ckpt/qwen3-8b")
    llm_raw_dir: Path = Path("results/llm_raw")
    preds_dir: Path = Path("results/preds")


@dataclass(frozen=True)
class SubgraphConfig:
    dis_gen_cutoff: float = 0.30
    base_labels: tuple[str, ...] = (
        "DRG-DRG",
        "DRG-DIS",
        "DRG-GEN",
        "DRG-PHE",
        "DRG-BPO",
        "DIS-PHE",
        "DIS-DIS",
        "PHE-PHE",
        "GEN-GEN",
        "PWY-GEN",
    )


@dataclass(frozen=True)
class SetsConfig:
    min_shared_phenotypes: int = 3
    min_disease_overlap: float = 0.30
    min_shared_targets: int = 2
    tier2_pharmacological_only: bool = True
    include_phe_contra: bool = True
    include_off_label_min_phase: float = 3.0
    pk_relations: tuple[str, ...] = ("ENZYME", "TRANSPORTER", "CARRIER")
    generic_phenotypes: tuple[str, ...] = (
        "nausea",
        "vomiting",
        "diarrhea",
        "diarrhoea",
        "constipation",
        "abdominal pain",
        "dyspepsia",
        "dry mouth",
        "decreased appetite",
        "anorexia",
        "flatulence",
        "fatigue",
        "asthenia",
        "malaise",
        "pyrexia",
        "fever",
        "chills",
        "pain",
        "edema",
        "oedema",
        "peripheral edema",
        "weight increased",
        "weight decreased",
        "weakness",
        "headache",
        "dizziness",
        "vertigo",
        "insomnia",
        "somnolence",
        "lethargy",
        "sedation",
        "rash",
        "pruritus",
        "erythema",
        "urticaria",
        "hyperhidrosis",
        "sweating",
        "cough",
        "dyspnea",
        "dyspnoea",
        "nasopharyngitis",
        "back pain",
        "arthralgia",
        "myalgia",
        "injection site reaction",
    )


@dataclass(frozen=True)
class SplitsConfig:
    threshold: float = 0.60
    fractions: tuple[float, float, float] = (0.6, 0.2, 0.2)
    seed: int = 42
    fp_radius: int = 2
    fp_bits: int = 2048
    no_smiles_policy: str = "train_only"
    stripped_heldout_relations: tuple[tuple[str, str], ...] = (
        ("DRG-PHE", "INDICATION"),
        ("DRG-PHE", "OFF_LABEL_USE"),
        ("DRG-BPO", "INDICATION"),
    )


@dataclass(frozen=True)
class MatchedPairsConfig:
    max_log2_gap: float = 1.0
    seed: int = 42
    review_sample_size: int = 30


@dataclass(frozen=True)
class PhenotypeLeakConfig:
    relation: str = "CONTRAINDICATION"


@dataclass(frozen=True)
class DataConfig:
    dataset_version: str = "3.2"
    subgraph: SubgraphConfig = field(default_factory=SubgraphConfig)
    sets: SetsConfig = field(default_factory=SetsConfig)
    splits: SplitsConfig = field(default_factory=SplitsConfig)
    matched_pairs: MatchedPairsConfig = field(default_factory=MatchedPairsConfig)
    phenotype_leak: PhenotypeLeakConfig = field(default_factory=PhenotypeLeakConfig)


@dataclass(frozen=True)
class BaselinesConfig:
    max_gene_hops: int = 4
    split_id: str = "test_v1"


@dataclass(frozen=True)
class KGEConfig:
    model: str = "RotatE"
    ablation_mode: str = "typed"
    embedding_dim: int = 200
    num_epochs: int = 100
    batch_size: int = 2048
    seeds: tuple[int, ...] = (42, 43, 44)
    split_id: str = "test_v1"
    hard_negative_fraction: float = 0.5
    val_fraction: float = 0.05
    early_stop_frequency: int = 10
    early_stop_patience: int = 3
    early_stop_delta: float = 0.002


@dataclass(frozen=True)
class TxGNNConfig:
    split_id: str = "test_v1"
    model_name: str = "txgnn_explorer_full_graph"
    review_n_samples: int = 50
    review_seed: int = 42


@dataclass(frozen=True)
class LLMConfig:
    model: str = "qwen3-8b-hf"
    zeroshot_model: str = "qwen3:8b"
    backend: str = "ollama"
    base_url: str = "http://127.0.0.1:11434"
    num_ctx: int = 2048
    zeroshot_num_ctx: int = 512
    top_logprobs: int = 20
    timeout_s: float = 120.0
    seed: int = 42
    max_paths: int = 20
    max_chars: int = 3000
    mask_exact_name_phenotype: bool = True
    include_drg_phe_contra: bool = True
    include_drg_drg: bool = True
    split_id: str = "test_v1"
    regimes: tuple[str, ...] = ("zeroshot", "undirected", "signed", "shuffled", "randomtext")
    hf_repo: str = "Qwen/Qwen3-8B-GGUF"
    hf_file: str = "Qwen3-8B-Q4_K_M.gguf"
    download_workers: int = 4


@dataclass(frozen=True)
class ModelsConfig:
    baselines: BaselinesConfig = field(default_factory=BaselinesConfig)
    kge: KGEConfig = field(default_factory=KGEConfig)
    txgnn: TxGNNConfig = field(default_factory=TxGNNConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)


@dataclass(frozen=True)
class EvalConfig:
    split: str = "test"
    harm_tiers: tuple[int, ...] = (1,)
    min_group_diseases: int = 5
    n_degree_bins: int = 5
    n_draws: int = 100
    n_boot: int = 1000
    seed: int = 42
    flag_column: str = "path_after_mask"
    common_support_n_boot: int = 2000
    common_support_reference: str = "qwen3_8b_zeroshot"
    failure_max_rank: int = 20
    failure_max_rows_per_model: int = 100


@dataclass(frozen=True)
class CRCConfig:
    tier: int = 1
    alphas: tuple[float, ...] = (0.20, 0.10, 0.05)
    group_alpha: float = 0.10
    k: int = 10
    loss_bound: float = 1.0
    n_lambdas: int = 21
    seed: int = 42


@dataclass(frozen=True)
class SafetyConfig:
    crc: CRCConfig = field(default_factory=CRCConfig)


@dataclass(frozen=True)
class FiguresConfig:
    dpi: int = 200
    kge_modes: tuple[str, ...] = ("blind", "undirected", "typed", "harm_aware")


@dataclass(frozen=True)
class AppConfig:
    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    models: ModelsConfig = field(default_factory=ModelsConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    figures: FiguresConfig = field(default_factory=FiguresConfig)


def _section(raw: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    val = raw.get(key, {})
    return val if isinstance(val, Mapping) else {}


def _build_paths(raw: Mapping[str, Any]) -> PathsConfig:
    d = PathsConfig()
    return PathsConfig(
        data_dir=Path(raw.get("data_dir", d.data_dir)),
        raw_dir=Path(raw.get("raw_dir", d.raw_dir)),
        interim_dir=Path(raw.get("interim_dir", d.interim_dir)),
        processed_dir=Path(raw.get("processed_dir", d.processed_dir)),
        external_dir=Path(raw.get("external_dir", d.external_dir)),
        results_dir=Path(raw.get("results_dir", d.results_dir)),
        figures_dir=Path(raw.get("figures_dir", d.figures_dir)),
        reports_dir=Path(raw.get("reports_dir", d.reports_dir)),
        models_dir=Path(raw.get("models_dir", d.models_dir)),
        docs_dir=Path(raw.get("docs_dir", d.docs_dir)),
        kge_ckpt_dir=Path(raw.get("kge_ckpt_dir", d.kge_ckpt_dir)),
        llm_ckpt_dir=Path(raw.get("llm_ckpt_dir", d.llm_ckpt_dir)),
        llm_raw_dir=Path(raw.get("llm_raw_dir", d.llm_raw_dir)),
        preds_dir=Path(raw.get("preds_dir", d.preds_dir)),
    )


def _build_data(raw: Mapping[str, Any]) -> DataConfig:
    sg_raw = _section(raw, "subgraph")
    sg_def = SubgraphConfig()
    subgraph = SubgraphConfig(
        dis_gen_cutoff=float(sg_raw.get("dis_gen_cutoff", sg_def.dis_gen_cutoff)),
        base_labels=tuple(str(x) for x in sg_raw.get("base_labels", sg_def.base_labels)),
    )

    st_raw = _section(raw, "sets")
    st_def = SetsConfig()
    sets = SetsConfig(
        min_shared_phenotypes=int(st_raw.get("min_shared_phenotypes", st_def.min_shared_phenotypes)),
        min_disease_overlap=float(st_raw.get("min_disease_overlap", st_def.min_disease_overlap)),
        min_shared_targets=int(st_raw.get("min_shared_targets", st_def.min_shared_targets)),
        tier2_pharmacological_only=bool(st_raw.get("tier2_pharmacological_only", st_def.tier2_pharmacological_only)),
        include_phe_contra=bool(st_raw.get("include_phe_contra", st_def.include_phe_contra)),
        include_off_label_min_phase=float(st_raw.get("include_off_label_min_phase", st_def.include_off_label_min_phase)),
        pk_relations=tuple(str(x) for x in st_raw.get("pk_relations", st_def.pk_relations)),
        generic_phenotypes=tuple(str(x) for x in st_raw.get("generic_phenotypes", st_def.generic_phenotypes)),
    )

    sp_raw = _section(raw, "splits")
    sp_def = SplitsConfig()
    fracs = tuple(float(x) for x in sp_raw.get("fractions", sp_def.fractions))
    if len(fracs) != 3:
        raise ValueError(f"data.splits.fractions must have length 3, got {fracs!r}")
    stripped_raw = sp_raw.get("stripped_heldout_relations", sp_def.stripped_heldout_relations)
    stripped = tuple((str(pair[0]), str(pair[1])) for pair in stripped_raw)
    splits = SplitsConfig(
        threshold=float(sp_raw.get("threshold", sp_def.threshold)),
        fractions=(fracs[0], fracs[1], fracs[2]),
        seed=int(sp_raw.get("seed", sp_def.seed)),
        fp_radius=int(sp_raw.get("fp_radius", sp_def.fp_radius)),
        fp_bits=int(sp_raw.get("fp_bits", sp_def.fp_bits)),
        no_smiles_policy=str(sp_raw.get("no_smiles_policy", sp_def.no_smiles_policy)),
        stripped_heldout_relations=stripped,
    )

    mp_raw = _section(raw, "matched_pairs")
    mp_def = MatchedPairsConfig()
    matched_pairs = MatchedPairsConfig(
        max_log2_gap=float(mp_raw.get("max_log2_gap", mp_def.max_log2_gap)),
        seed=int(mp_raw.get("seed", mp_def.seed)),
        review_sample_size=int(mp_raw.get("review_sample_size", mp_def.review_sample_size)),
    )

    pl_raw = _section(raw, "phenotype_leak")
    pl_def = PhenotypeLeakConfig()
    phenotype_leak = PhenotypeLeakConfig(
        relation=str(pl_raw.get("relation", pl_def.relation)),
    )

    return DataConfig(
        dataset_version=str(raw.get("dataset_version", DataConfig().dataset_version)),
        subgraph=subgraph,
        sets=sets,
        splits=splits,
        matched_pairs=matched_pairs,
        phenotype_leak=phenotype_leak,
    )


def _build_models(raw: Mapping[str, Any]) -> ModelsConfig:
    b_raw = _section(raw, "baselines")
    b_def = BaselinesConfig()
    baselines = BaselinesConfig(
        max_gene_hops=int(b_raw.get("max_gene_hops", b_def.max_gene_hops)),
        split_id=str(b_raw.get("split_id", b_def.split_id)),
    )

    k_raw = _section(raw, "kge")
    k_def = KGEConfig()
    kge = KGEConfig(
        model=str(k_raw.get("model", k_def.model)),
        ablation_mode=str(k_raw.get("ablation_mode", k_def.ablation_mode)),
        embedding_dim=int(k_raw.get("embedding_dim", k_def.embedding_dim)),
        num_epochs=int(k_raw.get("num_epochs", k_def.num_epochs)),
        batch_size=int(k_raw.get("batch_size", k_def.batch_size)),
        seeds=tuple(int(s) for s in k_raw.get("seeds", k_def.seeds)),
        split_id=str(k_raw.get("split_id", k_def.split_id)),
        hard_negative_fraction=float(k_raw.get("hard_negative_fraction", k_def.hard_negative_fraction)),
        val_fraction=float(k_raw.get("val_fraction", k_def.val_fraction)),
        early_stop_frequency=int(k_raw.get("early_stop_frequency", k_def.early_stop_frequency)),
        early_stop_patience=int(k_raw.get("early_stop_patience", k_def.early_stop_patience)),
        early_stop_delta=float(k_raw.get("early_stop_delta", k_def.early_stop_delta)),
    )

    t_raw = _section(raw, "txgnn")
    t_def = TxGNNConfig()
    txgnn = TxGNNConfig(
        split_id=str(t_raw.get("split_id", t_def.split_id)),
        model_name=str(t_raw.get("model_name", t_def.model_name)),
        review_n_samples=int(t_raw.get("review_n_samples", t_def.review_n_samples)),
        review_seed=int(t_raw.get("review_seed", t_def.review_seed)),
    )

    l_raw = _section(raw, "llm")
    l_def = LLMConfig()
    llm = LLMConfig(
        model=str(l_raw.get("model", l_def.model)),
        zeroshot_model=str(l_raw.get("zeroshot_model", l_def.zeroshot_model)),
        backend=str(l_raw.get("backend", l_def.backend)),
        base_url=str(l_raw.get("base_url", l_def.base_url)),
        num_ctx=int(l_raw.get("num_ctx", l_def.num_ctx)),
        zeroshot_num_ctx=int(l_raw.get("zeroshot_num_ctx", l_def.zeroshot_num_ctx)),
        top_logprobs=int(l_raw.get("top_logprobs", l_def.top_logprobs)),
        timeout_s=float(l_raw.get("timeout_s", l_def.timeout_s)),
        seed=int(l_raw.get("seed", l_def.seed)),
        max_paths=int(l_raw.get("max_paths", l_def.max_paths)),
        max_chars=int(l_raw.get("max_chars", l_def.max_chars)),
        mask_exact_name_phenotype=bool(l_raw.get("mask_exact_name_phenotype", l_def.mask_exact_name_phenotype)),
        include_drg_phe_contra=bool(l_raw.get("include_drg_phe_contra", l_def.include_drg_phe_contra)),
        include_drg_drg=bool(l_raw.get("include_drg_drg", l_def.include_drg_drg)),
        split_id=str(l_raw.get("split_id", l_def.split_id)),
        regimes=tuple(str(r) for r in l_raw.get("regimes", l_def.regimes)),
        hf_repo=str(l_raw.get("hf_repo", l_def.hf_repo)),
        hf_file=str(l_raw.get("hf_file", l_def.hf_file)),
        download_workers=int(l_raw.get("download_workers", l_def.download_workers)),
    )
    return ModelsConfig(baselines=baselines, kge=kge, txgnn=txgnn, llm=llm)


def _build_eval(raw: Mapping[str, Any]) -> EvalConfig:
    d = EvalConfig()
    return EvalConfig(
        split=str(raw.get("split", d.split)),
        harm_tiers=tuple(int(t) for t in raw.get("harm_tiers", d.harm_tiers)),
        min_group_diseases=int(raw.get("min_group_diseases", d.min_group_diseases)),
        n_degree_bins=int(raw.get("n_degree_bins", d.n_degree_bins)),
        n_draws=int(raw.get("n_draws", d.n_draws)),
        n_boot=int(raw.get("n_boot", d.n_boot)),
        seed=int(raw.get("seed", d.seed)),
        flag_column=str(raw.get("flag_column", d.flag_column)),
        common_support_n_boot=int(raw.get("common_support_n_boot", d.common_support_n_boot)),
        common_support_reference=str(raw.get("common_support_reference", d.common_support_reference)),
        failure_max_rank=int(raw.get("failure_max_rank", d.failure_max_rank)),
        failure_max_rows_per_model=int(raw.get("failure_max_rows_per_model", d.failure_max_rows_per_model)),
    )


def _build_safety(raw: Mapping[str, Any]) -> SafetyConfig:
    c_raw = _section(raw, "crc")
    c_def = CRCConfig()
    crc = CRCConfig(
        tier=int(c_raw.get("tier", c_def.tier)),
        alphas=tuple(float(a) for a in c_raw.get("alphas", c_def.alphas)),
        group_alpha=float(c_raw.get("group_alpha", c_def.group_alpha)),
        k=int(c_raw.get("k", c_def.k)),
        loss_bound=float(c_raw.get("loss_bound", c_def.loss_bound)),
        n_lambdas=int(c_raw.get("n_lambdas", c_def.n_lambdas)),
        seed=int(c_raw.get("seed", c_def.seed)),
    )
    return SafetyConfig(crc=crc)


def _build_figures(raw: Mapping[str, Any]) -> FiguresConfig:
    d = FiguresConfig()
    return FiguresConfig(
        dpi=int(raw.get("dpi", d.dpi)),
        kge_modes=tuple(str(m) for m in raw.get("kge_modes", d.kge_modes)),
    )


def resolve_config_path(config_path: Path | str | None = None) -> Path | None:
    """Resolve explicit ``config_path`` > ``$CURE_CONFIG`` > ``config.yaml`` if present."""
    if config_path is not None and str(config_path).strip():
        resolved = Path(config_path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Config file not found at '{resolved}'.")
        return resolved
    env_val = os.environ.get(ENV_CONFIG_PATH, "").strip()
    if env_val:
        resolved = Path(env_val)
        if not resolved.is_file():
            raise FileNotFoundError(f"Config file from ${ENV_CONFIG_PATH} not found at '{resolved}'.")
        return resolved
    cwd_cfg = Path("config.yaml")
    if cwd_cfg.is_file():
        return cwd_cfg
    if DEFAULT_CONFIG_PATH.is_file():
        return DEFAULT_CONFIG_PATH
    return None


def load_config(config_path: Path | str | None = None) -> AppConfig:
    """Load ``config.yaml`` into typed immutable configuration dataclasses."""
    path = resolve_config_path(config_path)
    if path is None:
        return AppConfig()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected YAML mapping in '{path}', got {type(raw).__name__}.")
    return AppConfig(
        paths=_build_paths(_section(raw, "paths")),
        data=_build_data(_section(raw, "data")),
        models=_build_models(_section(raw, "models")),
        eval=_build_eval(_section(raw, "eval")),
        safety=_build_safety(_section(raw, "safety")),
        figures=_build_figures(_section(raw, "figures")),
    )


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    """Cached default configuration loaded from ``$CURE_CONFIG`` / ``config.yaml``."""
    return load_config()


def reset_config_cache() -> None:
    """Clear ``get_config()`` cache (useful in tests changing ``$CURE_CONFIG``)."""
    get_config.cache_clear()


def add_config_arg(parser: argparse.ArgumentParser) -> None:
    """Register the shared optional ``--config`` CLI argument."""
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=f"Path to YAML config file (overrides ${ENV_CONFIG_PATH}; defaults to config.yaml).",
    )


__all__ = [
    "AppConfig",
    "BaselinesConfig",
    "CRCConfig",
    "DataConfig",
    "ENV_CONFIG_PATH",
    "EvalConfig",
    "FiguresConfig",
    "KGEConfig",
    "LLMConfig",
    "MatchedPairsConfig",
    "ModelsConfig",
    "PathsConfig",
    "PhenotypeLeakConfig",
    "SafetyConfig",
    "SetsConfig",
    "SplitsConfig",
    "SubgraphConfig",
    "TxGNNConfig",
    "add_config_arg",
    "get_config",
    "load_config",
    "reset_config_cache",
    "resolve_config_path",
]
