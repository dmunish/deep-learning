# Phase 2 Execution Plan: Polarity Blindness vs. Polarity Collapse
**Project:** *Polarity Blindness or Polarity Collapse? Disentangling Negative Supervision, Popularity Confounding, and Memorization in Drug-Repurposing Safety Benchmarks*  
**Team Size:** 3 Members (`T1`, `T2`, `T3`) + Shared Tasks (`[ANY]`)  
**Target Timeline:** 3–4 Weeks (Sprint-based)  
**Deliverable:** DL Course Project + Workshop/Benchmark-Ready Paper + Reproducible Repository

---

## 1. Strategic Overview & Core Thesis

Phase 1 (`Cure_Or_Cause_Report.pdf`) established an important audit question—whether drug-repurposing models put contraindicated drugs beside known treatments—but relied on a single seed, 20 epochs with loss still falling, transductive `RotatE` on cold-start drugs, loose ~2× degree matching, and one 4-bit quantized LLM prompt run.

Meanwhile, the 2024–2026 literature reveals a sharp empirical contradiction:
* Several recent systems—**TxGNN** (Huang et al., 2024), **BioPathNet** (Hu et al., 2024; Hu et al., 2026), **Comic** (Aamer et al., 2025), **Abo-Dahab et al. (2026)**, and **Sheng et al. (2026)**—report that contraindication-aware or hard-negative supervision *improves or preserves* indication retrieval alongside safety separation.
* Our Phase 1 `harm_aware` `RotatE` configuration saw the opposite: polarity AUROC rose (`0.441` → `0.686`), while `Hits@10` collapsed (`0.061` → `0.001`).

**Phase 2 Core Thesis:**  
Rather than inventing a massive custom Graph Transformer from scratch (where **FLASH**, Mottaqi et al., 2026, already occupies motif-aware signed GNNs), Phase 2 delivers **three crisp, deep-learning-forward contributions**:
1. **A Leakage-Safe, Multi-Tier Safety Benchmark (`Benchmark v2`):** Grounded in ontology-aligned public resources (`SIDEKICK`, `DrugCentral`, `SIDER 4`, `WITHDRAWN`), progressive split difficulty (`warm-start` → `cold-drug` → `double-cold`), tighter degree/target caliper matching, and one external/temporal check.
2. **Solving the Negative-Sampling Paradox (The DL Core):** Multi-seed PyTorch training across two KGE backbones (`RotatE` + `ComplEx`/`TransE`) plus an **inductive neural two-tower model**, systematically testing *when* contraindication supervision preserves retrieval vs. causes collapse—anchored by our proposed **decoupled, relation-balanced curriculum hard-negative loss**.
3. **Anti-Memorization LLM Reasoning Controls:** Full-precision (`BF16`/`FP8`) multi-model vLLM logit probing on Modal adding **drug-name masking** and **natural-language path prompts** alongside Phase 1's shuffled and random-text controls.

---

## 2. Team & Hardware Allocation

| Member / Pool | Hardware Available | Primary Ownership |
| :--- | :--- | :--- |
| **`T1` — DL Training Lead** | **Google AI Pro Colab** (200 CCUs/mo; **L4 24 GB**, **A100 40 GB**). *Note: no background execution; save checkpoints every epoch to Google Drive.* | Heavy single-GPU KGE ablation grid, inductive PyTorch two-tower model, proposed decoupled curriculum loss, per-relation loss curves, embedding-geometry diagnostics. |
| **`T2` — Data & Benchmark Lead** | Laptop + Free Colab (**T4 16 GB**, 12 hr max) | `Benchmark v2` construction, multi-source safety tier join, split ladder (`warm`/`cold-drug`/`double-cold` + target/ATC/UMAP), caliper degree matching, inverse-edge filter, leakage unit tests, external/temporal snapshot. |
| **`T3` — Eval, LLM & Systems Lead** | Laptop + Free Colab (**T4 16 GB**) + **Shared Modal Starter** ($30/mo, 3 seats, persistent Volumes, up to 10 concurrent GPUs) | Phase 1 zero-cost diagnostics, Modal **vLLM** multi-model masked LLM probe, KEGG directed signed-path symbolic baseline, common-support evaluation harness, paired stats/CIs, plots, paper build. |
| **`[ANY]` — Shared / Unblockable** | Any laptop / Free Colab | Tasks that require no specialized hardware or exclusive state and can be picked up by whoever finishes a block first. |

### Modal `$30/mo` Budget Guardrails
| Bucket | Target Spend | Purpose |
| :--- | :--- | :--- |
| **LLM Probe (`vLLM`)** | **$6–$10** | Parallel `BF16`/`FP8` scoring across 3 open-weight models (8B on L4/A10, 27B–32B on L40S/A100-80GB) with prefix caching. |
| **Parallel KGE Burst / Inductive Runs** | **$10–$14** | Overflow multi-seed runs (up to 10 containers in parallel) + optional scoped `BioPathNet` test with hard timeout/OOM cap. |
| **Buffer** | **$6–$10** | Reserved for reruns, OOM retries, and reviewer/instructor polish. |

---

## 3. Anti-Blocking Strategy & Interface Contracts

To guarantee **minimal blocking** between `T1`, `T2`, and `T3`:

1. **Contract-First Schema Freeze (Day 1, `[ANY]`):** Freeze the exact Parquet/CSV column schemas for `Benchmark v2` *before* `T2` finishes downloading external databases.
2. **Immediate Unblock via Phase 1 Artifacts:** `T1` (training scripts, decoupled loss, relation-wise logging, embedding diagnostics) and `T3` (evaluation harness, vLLM scripts, paired bootstrap stats) **develop and unit-test immediately against Phase 1's existing OptimusKG files + a tiny 200-node mock fixture**. When `T2` drops `Benchmark v2` onto the shared Modal Volume / Google Drive, `T1` and `T3` only swap `--data_dir`.
3. **Immutable Versioned Drops:** `T2` writes versioned snapshots (`v2.0`, `v2.1`) with SHA-256 manifests. Nobody reads half-written data.

### Frozen Data Contract (v2 Schema)
All pipelines read strictly from these 5 files inside `data/benchmark_v2/`:
* `triples.parquet`: `[head_id, relation, tail_id, source, edge_polarity, is_inverse]`
* `labels_safety.parquet`: `[drug_id, disease_id, tier, source, split_warm, split_cold_drug, split_double_cold, split_target_atc]`
  * `tier` values: `indication`, `contraindication_abs`, `contraindication_rel`, `warning_boxed`, `adr_signal`, `withdrawn`, `dual_polarity_overlap`, `unknown`
* `matched_pairs.parquet`: `[pair_id, disease_id, benefit_drug_id, harm_drug_id, degree_bin, target_count_diff, harm_tier, is_reachable_but_invalid, is_rare_disease]`
* `drug_features.parquet`: `[drug_id, morgan_fp_1024, target_action_vec, atc_l2, graph_degree, drug_name, aliases_json]`
* `manifest.json`: SHA-256 hashes, row counts, split counts, and leakage-check pass/fail flags.

---

## 4. Work Breakdown by Module

### Track 0: Immediate Zero-GPU Diagnostics (Days 1–2)
*Zero training cost—extracts immediate findings from existing Phase 1 outputs and unblocks paper writing.*

| ID | Task | Owner | Blocking / Dependencies | Deliverable |
| :--- | :--- | :--- | :--- | :--- |
| **M0.1** | Score `f(u, INDICATION, d) - f(u, CONTRAINDICATION, d)` on existing Phase 1 `undirected` and `typed` RotatE checkpoints. | **`T3`** *(or `[ANY]`)* | None (Phase 1 checkpoints exist) | CSV + 1-paragraph finding: do existing embeddings already encode sign? |
| **M0.2** | Compute degree-stratified polarity AUROC on Phase 1 predictions to test whether unmatched `AUROC < 0.50` is driven by degree inversion (`Degree prior`: `0.380` unmatched vs `0.539` matched). | **`T3`** *(or `[ANY]`)* | None | Plot + table in `results/phase1_diagnostics/` |
| **M0.3** | Compute direct paired bootstrap CIs for `KG signed - KG undirected` and `KG signed - KG shuffled` (Phase 1 Table 7 only compared against `zero-shot`). | **`[ANY]`** | None | Updated paired table |
| **M0.4** | Audit the **339 dual-polarity overlap pairs** (drugs listed as both benefit and harm for the same disease) for conditional/contextual examples (e.g., Parekh et al., 2026). | **`[ANY]`** | None | Summary table + 3 concrete examples |
| **M0.5** | Create `data/mock_v2/` (200-node synthetic fixture matching the Section 3 schema) and commit `schemas.py` + interface tests. | **`[ANY]`** | None | Unblocks `T1` and `T3` Day 1 |

---

### Track 1: Benchmark v2 & Leakage-Safe Splits (Week 1)
*Owner: **`T2`** (with `[ANY]` helpers for documentation and dataset downloads).*

| ID | Task | Owner | Blocking / Dependencies | Deliverable |
| :--- | :--- | :--- | :--- | :--- |
| **M1.1** | Pull and normalize public safety labels from **SIDEKICK** (FDA SPL, MONDO/HPO/RxNorm; Ashhad et al., 2025), **DrugCentral** (Halip et al., 2023), **SIDER 4** (Kuhn et al., 2015), and **WITHDRAWN** (via ChEMBL; Gaulton et al., 2016; Griesenauer et al., 2019). Keep `unknown` strictly separate from known negatives (Brown et al., 2017). | **`T2`** | None | `labels_safety.parquet` |
| **M1.2** | Build the progressive **split ladder** (Bernett et al., 2025; Abou-Abbas et al., 2026; Briere et al., 2026): `warm-start`, `cold-drug` (Tanimoto $\ge 0.60$ + **UMAP clustering**, Guo et al., 2025 + **target/ATC class**), and `double-cold` (unseen drug + unseen disease area). | **`T2`** | M1.1 | Split columns in `labels_safety.parquet` |
| **M1.3** | Filter symmetric and inverse drug–disease edges (Furukawa et al., 2025) and write automated leakage assertions (zero analogue overlap, zero inverse leaks, zero cold-start drug–disease edges in train). | **`T2`** | M1.2 | Passing pytest suite |
| **M1.4** | Build tighter **caliper-matched benefit/harm pairs** (matching on graph degree *and* target count) so `Degree prior` drops close to `0.50`. Flag `is_reachable_but_invalid` (Ling et al., 2026) and `is_rare_disease` pairs. | **`T2`** | M1.1, M1.2 | `matched_pairs.parquet` |
| **M1.5** | Extract `drug_features.parquet` (1024-bit Morgan fingerprints, target-action vectors, ATC level 2, drug names/aliases for masking). | **`[ANY]`** | M1.1 | `drug_features.parquet` |
| **M1.6** | Build **one** external/temporal check: either two quarterly **Open Targets** snapshots (KG-bench protocol; Wei et al., 2025) or a **PharMeBINet / Hetionet** transfer slice (Königs et al., 2022; Himmelstein et al., 2017). *Quarantine PrimeKG from any TxGNN comparison.* | **`T2`** *(can hand off download to `[ANY]`)* | M1.1 | `data/external_check/` |
| **M1.7** | Upload frozen `Benchmark v2.0` + `manifest.json` (SHA-256) to the shared Modal Volume and Google Drive, and write the **Datasheet** noting known gaps (e.g., MeDIC v1.0 flattening context, SIDEKICK lacking frequencies). | **`T2`** *(datasheet: `[ANY]`)* | M1.1–M1.4 | Frozen `v2.0` release |

---

### Track 2: Deep Learning Core — The Negative-Sampling Paradox (Weeks 1–2)
*Owner: **`T1`** (AI Pro Colab A100-40GB / L4, plus Modal burst containers if needed).*  
*Note: `T1` builds and smoke-tests all training code on `mock_v2` / Phase 1 data during Week 1 so Week 2 is pure execution.*

| ID | Task | Owner | Blocking / Dependencies | Deliverable |
| :--- | :--- | :--- | :--- | :--- |
| **M2.1** | Refactor KGE trainer in PyTorch/PyKEEN to support: **3–5 seeds**, validation **early stopping to plateau**, epoch-by-epoch checkpointing to Google Drive, and **per-relation loss logging** (`L_IND`, `L_CONTRA`, `L_BG`, plus gradient norms). | **`T1`** | Mock fixture M0.5 (swap to `v2.0` at M1.7) | Clean `train_kge.py` |
| **M2.2** | Run **backbone & scoring-head ablation** across **2 KGE backbones** (`RotatE` + `ComplEx` or `TransE`): compare `f(u, IND, d)`, `f(u, IND, d) - f(u, CONTRA, d)`, and **dual-relation heads** $p(\text{drug} \mid \text{disease}, r)$ (BioPathNet-style; Hu et al., 2024). | **`T1`** | M2.1, M1.7 | `results/kge_heads/` |
| **M2.3** | Run the **Negative-Sampling Paradox Grid** (3–5 seeds): (a) uniform random, (b) mixed hard-negative fraction $\alpha \in \{0.05, 0.15, 0.25, 0.50\}$ with dynamic per-step resampling (Abo-Dahab et al., 2026), (c) degree-based hard negatives (Comic; Aamer et al., 2025), and (d) PU-style selective sampling (Nguyen et al., 2026). | **`T1`** *(can split seeds across Modal burst)* | M2.1, M1.7 | `results/neg_sampling_grid/` |
| **M2.4** | **Proposed DL Method (Lightweight Fix):** Implement and ablate a **decoupled, relation-balanced curriculum hard-negative loss** ($\mathcal{L} = \mathcal{L}_{\text{IND}} + \lambda \mathcal{L}_{\text{CONTRA}}$ with curriculum $\alpha(t)$ applied only on contraindication negatives / separate normalization so sparse `CONTRAINDICATION` edges cannot crush `INDICATION` gradients). | **`T1`** | M2.1, M2.3 | `Our Proposed Fix` row in main table |
| **M2.5** | Train **inductive cold-start neural baseline**: PyTorch **Two-Tower MLP** taking `morgan_fp_1024` + `target_action_vec` + disease gene/embedding vector with separate `IND`/`CONTRA` heads. *(Optional `[ANY]` sanity check: LightGBM/XGBoost tabular baseline labeled clearly as non-DL.)* | **`T1`** *(GBDT: `[ANY]`)* | M1.5, M1.7 | `results/inductive_twotower/` |
| **M2.6** | **Representation & Training Diagnostics:** (a) plot `L_IND` vs `L_CONTRA` vs `L_BG` over epochs, (b) plot entity embedding norm vs. graph degree, and (c) measure cosine/angular distance between `INDICATION` and `CONTRAINDICATION` relation vectors across modes (*polarity drift*; Mottaqi et al., 2026). | **`T1`** *(plotting: `[ANY]`)* | M2.2–M2.4 | Diagnostic figures for DL report |
| **M2.7** | *(Optional Stretch, Hard $3 Cap)* Smoke-test official `BioPathNet` code (`github.com/emyyue/BioPathNet`) on a slimmed drug–gene–disease slice on Modal A100-40GB. Abort cleanly if OOM. | **`T1`** | M1.7 | Reference row or documented OOM note |

---

### Track 3: Symbolic Check, Multi-Model LLM Probe & Common-Support Eval (Weeks 1–3)
*Owner: **`T3`** (Shared Modal `$30/mo` vLLM + laptop/Free Colab).*

| ID | Task | Owner | Blocking / Dependencies | Deliverable |
| :--- | :--- | :--- | :--- | :--- |
| **M3.1** | Build **common-support evaluation harness** (`eval_harness.py`): outputs exact intersection metrics (`Hits@10`, `Harm@10`, `Matched-pair acc.`, `Polarity AUROC`), **both** disease and drug coverage columns, **macro-F1/AUPRC** across safety tiers, **confusion matrices**, and **ordinal harm penalty**. | **`T3`** | Mock fixture M0.5 | Reusable `eval_harness.py` |
| **M3.2** | Implement **statistical protocol**: hierarchical bootstrap over diseases and training seeds, paired permutation tests for cross-model differences, and multiple-comparison correction (Benjamini–Hochberg). | **`[ANY]`** | M3.1 | `stats.py` + unit tests |
| **M3.3** | Implement **KEGG directed signed-path symbolic baseline** (DeepEvidence-style; Wang et al., 2025): multiply `+1` (activation) / `-1` (inhibition) along drug→gene→disease paths on the KEGG-covered subset to test explicit sign composition vs. uncomposed `RotatE typed`. | **`T3`** *(or `[ANY]`)* | M1.7 | Symbolic reference slice |
| **M3.4** | Build **Modal `vLLM` scoring script** with prefix caching, supporting `log P(Yes) - log P(No)`, **drug-name masking** (`DRUG_X42` + stripping leaking synonyms), **2–3 prompt templates**, and **natural-language coherent path prompts** (Y-Mol / K-Paths style; Ma et al., 2024; Abdullahi et al., 2025). | **`T3`** | M0.5 | `modal_llm_probe.py` |
| **M3.5** | Run **3-model full-precision LLM control probe** on a stratified slice of `matched_pairs.parquet` (e.g., `Qwen3-8B`, a second 7–9B instruction/biomedical model, and a 27B–32B model like `TxGemma-27B` in BF16/FP8 on L40S/A100-80GB). Include `zero-shot`, `undirected`, `signed`, `shuffled`, `random text`, and `name-masked`, stratified by `is_reachable_but_invalid` and `is_rare_disease`. | **`T3`** | M3.4, M1.7 | `results/llm_probe/` |

---

### Track 4: Synthesis, Figures & Paper Writing (Week 3–4)

| ID | Task | Owner | Blocking / Dependencies | Deliverable |
| :--- | :--- | :--- | :--- | :--- |
| **M4.1** | Generate final camera-ready figures directly from locked CSVs: (1) `Hits@10` vs. `Polarity AUROC` Pareto front, (2) Negative-Sampling Paradox heatmap ($\alpha$ × strategy), (3) per-relation loss curves showing collapse vs. proposed fix, (4) LLM masked vs. unmasked paired forest plot, (5) degree-stratified AUROC diagnostic. | **`[ANY]`** | M2.6, M3.1, M3.5 | `figures/*.pdf` |
| **M4.2** | Write **§1 Intro, §2 Related Work table** (contrasting *FLASH*, *MolBioKG*, *BioPathNet*, *Beyond Reachability*, *K-Paths*, *DrEval*), **§3 Benchmark v2 + Datasheet**, and **§7 Limitations**. | **`T2` + `[ANY]`** | M1.7 | Draft Markdown/LaTeX |
| **M4.3** | Write **§4 DL Methods, Proposed Curriculum Loss & Training Diagnostics** and **§5–6 Ablation Results**. | **`T1` + `T3`** | M2.6, M3.5, M4.1 | Complete paper draft |
| **M4.4** | **Citation & Reproducibility Audit:** Verify every primary PDF/DOI (especially `TxGNN` 2024 *Nature Medicine* and any 2025/2026 preprints summarized via Asta), standardize spelling (`RotatE`, `Mottaqi`, `Réda`), fix truncated DOIs, and run end-to-end `make reproduce` check. | **`[ANY]`** | M4.3 | Submission-ready repo & PDF |

---

## 5. Timeline & Minimal Sync Milestones

* **Day 1 Kickoff (30 min):** Freeze `schemas.py` (`M0.5`), create shared Modal workspace & Volume, assign `M0.1–M0.4` zero-cost diagnostics.
* **End of Week 1 Sync (Gate 1):** `T2` freezes and uploads `Benchmark v2.0` (`M1.7`). `T1` and `T3` confirm `train_kge.py`, `eval_harness.py`, and `modal_llm_probe.py` pass smoke tests on `mock_v2`.
* **End of Week 2 Sync (Gate 2):** `T1` finishes core KGE/inductive sweeps + proposed curriculum loss (`M2.2–M2.6`). `T3` finishes Modal `vLLM` probe (`M3.5`) and KEGG check (`M3.3`).
* **End of Week 3 (Gate 3):** All tables generated on exact common support via `eval_harness.py`. Figures locked (`M4.1`), paper draft complete (`M4.2–M4.3`).
* **Week 4 Buffer:** Citation audit (`M4.4`), DL course slide deck (20% problem/setup, 40% DL training/loss/representations, 40% ablations/LLM controls), and final rehearsal.

---

## 6. Key References to Cite (Verify Primary PDFs Before Submission)

**Core Benchmark & Leakage Controls**
* **Brown, A. S., & Patel, C. J. (2017).** *A standard database for drug repositioning (repoDB).* Scientific Data.
* **Bernett, J., et al. (2025).** *From Hype to Health Check: Critical Evaluation of Drug Response Prediction Models with DrEval.* (Entity/context-disjoint evaluation).
* **Guo, R., et al. (2025).** *UMAP-based clustering split for rigorous evaluation of AI models for virtual screening on cancer cell lines.*
* **Abou-Abbas, L., et al. (2026).** *Protein and ligand novelty in drug-target interaction prediction.* (Warm / cold-drug / cold-target / double-cold ladder).
* **Briere, G., et al. (2026).** *Benchmarking the impact of data leakage on the performance of knowledge graph embedding models for biomedical link prediction.*
* **Furukawa, et al. (2025).** *Artificial Intelligence in Drug Discovery and Development: Raising Quality per Decision.* (Inverse/symmetric edge filtering, degree confounding).
* **Wei, et al. (2025).** *KG-bench: benchmarking graph neural network algorithms for drug repurposing.* (Open Targets quarterly temporal splits).

**Safety Resources & Ontologies**
* **Ashhad, et al. (2025).** *SIDEKICK: A Semantically Integrated Resource for Drug Effects, Indications, and Contraindications.*
* **Halip, L., et al. (2023).** *Exploring DrugCentral: from molecular structures to clinical effects.*
* **Kuhn, M., et al. (2015).** *The SIDER database of drugs and side effects (SIDER 4).*
* **Gaulton, A., et al. (2016) / Griesenauer, et al. (2019).** *ChEMBL / WITHDRAWN database.*
* **Königs, C., et al. (2022).** *The heterogeneous pharmacological medical biochemical network PharMeBINet.*
* **Himmelstein, D. S., et al. (2017).** *Systematic integration of biomedical knowledge prioritizes drugs for repurposing (Hetionet).* eLife, 6:e26726.
* **Parekh, et al. (2026).** *Condition-Gated Reasoning for Context-Dependent Biomedical Question Answering.*

**Models, Negative Sampling & Sign-Aware KGs**
* **Sun, Z., et al. (2019).** *RotatE: Knowledge Graph Embedding by Relational Rotation in Complex Space.* ICLR.
* **Huang, K., et al. (2024).** *A foundation model for clinician-centered drug repurposing (TxGNN).* Nature Medicine, 30(12), 3601–3613. *(Note: cited as 2023 preprint in some secondary summaries; cite the 2024 Nature Medicine version.)*
* **Hu, et al. (2024 / 2026).** *BioPathNet: Enhancing Link Prediction in Biomedical Knowledge Graphs through Path Representation Learning.*
* **Aamer, et al. (2025).** *Comic: explainable drug repurposing via contrastive masking for interpretable connections.*
* **Abo-Dahab, et al. (2026).** *Pharmacology knowledge graphs enable drug repurposing without chemical structure information.*
* **Nguyen, et al. (2026).** *A two-stage framework with contrastive representation learning for drug-disease association prediction under positive-unlabeled learning.*
* **Sheng, et al. (2026).** *Metapath2vec and attention-driven heterogeneous graph learning for prioritizing TCM-derived small molecules.*
* **Mottaqi, et al. (2026).** *FLASH: A Scalable Sign-Aware Multi-Omics Knowledge Graph Foundation Model for Mechanistic Drug Action and Clinical Response Predictions.* *(Verify spelling and code availability.)*
* **Wang, et al. (2025).** *DeepEvidence: Empowering Biomedical Discovery with Deep Knowledge Graph Research.* (KEGG directed path-polarity logic engine).

**Multi-Hop Reasoning & LLM+KG Controls**
* **Zhang, et al. (2026).** *MolBioKG: Grounding Out-of-Graph Molecules in Biomedical Knowledge Graphs via Multi-Resolution Structural Anchoring.*
* **Ling, et al. (2026).** *Beyond Reachability: A Relation-Semantic Reasoning Framework for Biomedical Multi-hop QA.* ("Reachable-but-invalid" problem).
* **Ma, et al. (2024).** *Y-Mol: A Multiscale Biomedical Knowledge-Guided Large Language Model for Drug Development.*
* **Abdullahi, et al. (2025).** *K-Paths: Reasoning over Graph Paths for Drug Repurposing and Drug Interaction Prediction.*