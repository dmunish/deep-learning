# Phase 2 Execution Plan (Fixed & Execution-Ready): Polarity Blindness vs. Polarity Collapse
**Project:** *Polarity Blindness or Polarity Collapse? Disentangling Negative Supervision, Popularity Confounding, and Memorization in Drug-Repurposing Safety Benchmarks*  
**Team Size:** 3 Members (`T1`, `T2`, `T3`) + Shared Tasks (`[ANY]`)  
**Target Timeline:** 3–4 Weeks (Sprint-based)  
**Deliverable:** DL Course Project + Workshop/Benchmark-Ready Paper + Reproducible Repository  
**Base Graph & Phase 1 Baseline:** `OptimusKG v3.2` (tag Phase 1 code/data as `v1/` in `github.com/dmunish/deep-learning` before refactoring)

---

## 1. Strategic Overview & Core Thesis

Phase 1 (`Cure_Or_Cause_Report.pdf` / `paper.pdf`) established an important audit question—whether drug-repurposing models put contraindicated drugs beside known treatments—but relied on a single seed, 20 epochs with loss still falling, transductive `RotatE` on cold-start drugs, loose ~2× degree matching, and one 4-bit quantized LLM prompt run.

Meanwhile, the 2024–2026 literature reports a contrasting pattern that we must audit carefully (checking whether differences stem from warm/random splits or unmatched AUROCs rather than training objectives alone):
* Several recent systems—**TxGNN** (Huang et al., 2024), **BioPathNet** (Hu et al., 2024; Hu et al., 2026), **Comic** (Aamer et al., 2025), **Abo-Dahab et al. (2026)**, and **Sheng et al. (2026)**—report that contraindication-aware or hard-negative supervision *improves or preserves* indication retrieval alongside safety separation.
* Our Phase 1 `harm_aware` `RotatE` configuration saw the opposite: polarity AUROC rose (`0.441` → `0.686`), while `Hits@10` collapsed (`0.061` → `0.001`).

**Phase 2 Core Thesis:**  
Rather than inventing a massive custom Graph Transformer from scratch (where **FLASH**, Mottaqi et al., 2026, already occupies motif-aware signed GNNs), Phase 2 delivers **three crisp, deep-learning-forward contributions**:
1. **A Leakage-Safe, Multi-Tier Safety Benchmark (`Benchmark v2`):** Anchored on frozen `OptimusKG v3.2` as the base graph, augmented with ontology-aligned public safety tiers (`SIDEKICK`, `DrugCentral`, `WITHDRAWN`, with `SIDER 4` as an optional auxiliary `adr_signal`), decoupled progressive splits (`warm-start`, `cold-drug-tanimoto`, `cold-drug-umap`, `cold-drug-target-atc`, `double-cold`), tighter degree/target caliper matching, and one external/temporal check.
2. **Solving the Negative-Sampling Paradox (The DL Core):** Multi-seed PyTorch training across two KGE backbones (`RotatE` + `ComplEx`) plus an **inductive neural two-tower model**, run through a staged compute funnel to separate *global vs. `L_IND`-only* negative sampling, relation balancing, and contraindication-count priors—anchored by our proposed **decoupled, relation-balanced curriculum hard-negative loss**.
3. **Anti-Memorization LLM Reasoning Controls:** Full-precision (`BF16`/`FP8`) multi-model vLLM logit probing on Modal adding **drug-name masking** (preserving targets/mechanisms) and **natural-language path prompts** alongside Phase 1's shuffled and random-text controls.

---

## 2. Team & Hardware Allocation

| Member / Pool | Hardware Available | Primary Ownership |
| :--- | :--- | :--- |
| **`T1` — DL Training Lead** | **Google AI Pro Colab** (200 CCUs/mo; **L4 24 GB**, **A100 40 GB**). *No background execution: checkpoint model, optimizer, scheduler, and RNG state every epoch to Google Drive.* | KGE ablation grid (staged funnel), inductive PyTorch two-tower model, decoupled curriculum loss, per-relation loss curves, embedding-geometry & contra-count diagnostics. |
| **`T2` — Data & Benchmark Lead** | Laptop + Free Colab (**T4 16 GB**, 12 hr max) | `Benchmark v2` construction on `OptimusKG v3.2`, safety tier join, decoupled split ladder, per-split degree/caliper matching, inverse-edge filter, leakage unit tests, external/temporal snapshot. |
| **`T3` — Eval, LLM & Systems Lead** | Laptop + Free Colab (**T4 16 GB**) + **Shared Modal Starter** ($30/mo, 3 seats, persistent Volumes, up to 10 concurrent GPUs) | Phase 1 artifact check + zero-cost diagnostics, Modal **vLLM** multi-model masked LLM probe, KEGG directed signed-path symbolic baseline, common-support evaluation harness, paired stats/CIs, plots, paper build. |
| **`[ANY]` — Shared / Unblockable** | Any laptop / Free Colab | Tasks requiring no specialized hardware or exclusive state; picked up by whoever finishes a block first. |

### Modal `$30/mo` Budget Guardrails
| Bucket | Target Spend | Purpose |
| :--- | :--- | :--- |
| **LLM Probe (`vLLM`)** | **$6–$10** | Parallel `BF16`/`FP8` scoring on a fixed stratified slice across 3 open-weight models (8B on L4/A10, 27B–32B on L40S/A100-80GB) with prefix caching. |
| **Parallel KGE Burst / Inductive Runs** | **$10–$14** | Overflow multi-seed runs for promoted configs (up to 10 containers in parallel) + optional scoped `BioPathNet` test with hard $3 timeout/OOM cap. |
| **Buffer** | **$6–$10** | Reserved for reruns, OOM retries, and reviewer/instructor polish. |

---

## 3. Anti-Blocking Strategy & Frozen v2 Data Contract

To guarantee **minimal blocking** and **zero cross-split leakage**:

1. **Contract-First Schema Freeze (Day 1, `[ANY]`):** Freeze the exact Parquet/JSON schemas below *before* `T2` finishes external database joins.
2. **Immediate Unblock via Phase 1 Artifacts + Mock Fixture:** `T1` and `T3` develop and unit-test immediately against `data/mock_v2/` (200-node synthetic fixture) + Phase 1's existing `OptimusKG` files. When `T2` drops `Benchmark v2.0` onto Modal Volume / Google Drive, `T1` and `T3` only swap `--data_dir`.
3. **Immutable Versioned Drops:** `T2` writes versioned snapshots (`v2.0`, `v2.1`) with SHA-256 manifests. Nobody reads half-written data.

### Frozen Data Contract (`data/benchmark_v2/` — 7 Files)
* **`triples.parquet`** *(background graph + explicit edge policy)*:  
  `[head_id, relation, tail_id, source, edge_polarity, is_inverse, is_drug_drug]`  
  * **Rule:** Contains **only non-drug–disease** background edges. Training drug–disease edges (`INDICATION`, `CONTRAINDICATION`) are injected dynamically from `labels_safety.parquet` for the active split (`train` only). `is_drug_drug == True` edges are **excluded by default in all splits** (matching Phase 1 leakage hygiene), with an optional `--include_ddi_warm` flag only for `warm-start` ablation.
* **`nodes.parquet`** *(type map + phenotype mask source)*:  
  `[node_id, node_type, name, aliases_json]`  
  * Required by `M3.4` to apply exact-name phenotype leak masking and identify entity types.
* **`labels_safety.parquet`**:  
  `[drug_id, disease_id, tier, source, split_warm, split_cold_drug_tanimoto, split_cold_drug_umap, split_cold_drug_target_atc, split_double_cold]`  
  * **`tier` enum:** `indication`, `contraindication_abs`, `contraindication_rel`, `warning_boxed`, `adr_signal`, `withdrawn`, `dual_polarity_overlap`, `unknown`.  
  * **Precedence rule:** If sources list a `(drug_id, disease_id)` pair as both `indication` and any harm tier (`contraindication_abs`, `contraindication_rel`, `warning_boxed`, `withdrawn`), assign `dual_polarity_overlap` and **exclude from all evaluation denominators**. Otherwise keep the highest-severity tier (`contraindication_abs` > `withdrawn` > `contraindication_rel` > `warning_boxed` > `adr_signal`). Keep `unknown` strictly separate from known negatives.
  * **Split enum (all `split_*` columns):** `train`, `val`, `cal`, `test` (approx. 60% / 10% / 10% / 20%, preserving Phase 1's `cal` split for tier thresholding / optional risk control).
* **`matched_pairs.parquet`**:  
  `[pair_id, split_name, split_partition, disease_id, benefit_drug_id, harm_drug_id, degree_bin, train_degree_diff, target_count_diff, harm_tier, is_reachable_but_invalid, is_rare_disease]`  
  * **Rule:** Pairs are constructed **within a single `split_name` and `split_partition`** using **training-graph degree computed for that split only** (never global degree).  
  * **`is_rare_disease` definition:** Flag `True` if disease has `< 5` known `indication` drugs in `labels_safety.parquet`.
* **`drug_features.parquet`**:  
  `[drug_id, morgan_fp_1024_b64, has_structure, target_action_indices, target_action_vals, atc_l2, drug_name, aliases_json]`  
  * **Rule:** No static `graph_degree` column here—training degree is computed per split (`split_stats.parquet` or inside `train_kge.py` / `eval_harness.py`) so test edges never leak into `graph_degree`. Structure-less biologics (`has_structure == False`) are assigned to `train` for Tanimoto/UMAP splits (matching Phase 1) and flagged explicitly. Sparse vector vocabulary mapping is stored in `manifest.json` (`target_vocab_path`).
* **`disease_features.parquet`**:  
  `[disease_id, disease_name, aliases_json, gene_indices, gene_vals, is_rare_disease]`  
  * Required by `M2.5` (inductive Two-Tower MLP disease encoder) and `M3.4` (LLM prompts + leak masking).
* **`manifest.json`**:  
  SHA-256 hashes, row counts, split counts, max connected-component fraction per split, caliper-matching yield & fallback flags, `target_vocab` path, and automated leakage-check pass/fail flags.

---

## 4. Work Breakdown by Module

### Track 0: Artifact Check & Zero-GPU Diagnostics (Days 1–2)
*Zero training cost—extracts immediate findings from Phase 1 outputs and verifies prerequisites.*

| ID | Task | Owner | Blocking / Dependencies | Deliverable |
| :--- | :--- | :--- | :--- | :--- |
| **M0.0** | **Artifact Verification Gate:** Confirm in `github.com/dmunish/deep-learning` (and local/Drive) whether trained Phase 1 `RotatE` checkpoints (`.pt`/PyKEEN) exist for `M0.1` and whether per-pair raw score CSVs exist for all 5 LLM regimes for `M0.3`. If checkpoints are absent, mark `M0.1` deferred to `M2.2`. | **`T3`** *(or `[ANY]`)* | None | Quick pass/fail note in repo README |
| **M0.1** | Score `f(u, INDICATION, d) - f(u, CONTRAINDICATION, d)` on existing Phase 1 `undirected` and `typed` RotatE checkpoints *(if `M0.0` confirms weights exist)*. | **`T3`** *(or `[ANY]`)* | M0.0 | CSV + 1-paragraph finding: do existing embeddings already encode sign? |
| **M0.2** | Compute degree-stratified polarity AUROC on Phase 1 predictions to test whether unmatched `AUROC < 0.50` is driven by degree inversion (`Degree prior`: `0.380` unmatched vs `0.539` matched). | **`T3`** *(or `[ANY]`)* | None | Plot + table in `results/phase1_diagnostics/` |
| **M0.3** | Compute direct paired bootstrap CIs for `KG signed - KG undirected` and `KG signed - KG shuffled` *(if `M0.0` confirms raw per-pair CSVs exist)*. | **`[ANY]`** | M0.0 | Updated paired table |
| **M0.4** | Audit the **339 dual-polarity overlap pairs** (drugs listed as both benefit and harm for the same disease) for conditional/contextual examples (e.g., Parekh et al., 2026). | **`[ANY]`** | None | Summary table + 3 concrete examples |
| **M0.5** | Create `data/mock_v2/` (200-node synthetic fixture matching the 7-file Section 3 schema) and commit `schemas.py` + interface tests. | **`[ANY]`** | None | Unblocks `T1` and `T3` Day 1 |

---

### Track 1: Benchmark v2 & Leakage-Safe Splits (Week 1)
*Owner: **`T2`** (with `[ANY]` helpers for documentation and dataset downloads). Base graph stays frozen at `OptimusKG v3.2`.*

| ID | Task | Owner | Blocking / Dependencies | Deliverable |
| :--- | :--- | :--- | :--- | :--- |
| **M1.1** | Augment frozen `OptimusKG v3.2` drug–disease labels with **SIDEKICK** (FDA SPL, MONDO/HPO/RxNorm; Ashhad et al., 2025), **DrugCentral** (Halip et al., 2023), and **WITHDRAWN** (via ChEMBL; Gaulton et al., 2016; Griesenauer et al., 2019). Apply Section 3 precedence rules. *(Stretch / auxiliary only: **SIDER 4**, Kuhn et al., 2015, mapped strictly to `adr_signal` and never mixed into headline Tier 1 contraindications.)* | **`T2`** | None | `labels_safety.parquet` |
| **M1.2** | Build **decoupled** split columns (Bernett et al., 2025; Abou-Abbas et al., 2026; Briere et al., 2026): `split_warm`, `split_cold_drug_tanimoto` (Tanimoto $\ge 0.60$), `split_cold_drug_umap` (UMAP clustering; Guo et al., 2025), `split_cold_drug_target_atc`, and `split_double_cold` (unseen drug + unseen disease area). *Do NOT merge Tanimoto + UMAP + ATC into a single connected-component split.* | **`T2`** | M1.1 | Split columns in `labels_safety.parquet` |
| **M1.3** | Filter symmetric and inverse drug–disease edges (Furukawa et al., 2025) and write automated pytest leakage assertions: zero analogue overlap across partitions, zero inverse leaks, zero cold-start drug–disease edges in train, and **max single connected-component fraction `< 0.25`** per drug split. | **`T2`** | M1.2 | Passing pytest suite |
| **M1.4** | Build per-split **caliper-matched benefit/harm pairs** using **split-local training degree** and target count so `Degree prior` drops close to `0.50`. **Yield fallback:** if strict dual-caliper matching drops below `500` test pairs, relax `target_count_diff` first and log the fallback in `manifest.json`. Flag `is_reachable_but_invalid` (Ling et al., 2026) and `is_rare_disease`. | **`T2`** | M1.1, M1.2 | `matched_pairs.parquet` |
| **M1.5** | Extract `nodes.parquet`, `drug_features.parquet` (1024-bit Morgan FP, target-action sparse vectors, ATC-L2, names/aliases), and `disease_features.parquet` (names/aliases, gene vectors). | **`[ANY]`** | M1.1 | `nodes.parquet`, `drug_features.parquet`, `disease_features.parquet` |
| **M1.6** | **Lock one external/temporal check:** Build **two quarterly Open Targets snapshots** (KG-bench protocol; Wei et al., 2025) *only after verifying* sufficient new safety/contraindication deltas exist between snapshots; otherwise fall back immediately to a **PharMeBINet** transfer slice (Königs et al., 2022). *(Avoid `Hetionet` 2017 due to heavy overlap with `PrimeKG`/`OptimusKG`/LLM pretraining; quarantine `PrimeKG` from any `TxGNN` comparison.)* | **`T2`** *(download: `[ANY]`)* | M1.1 | `data/external_check/` |
| **M1.7** | Upload frozen `Benchmark v2.0` + `manifest.json` (SHA-256) to shared Modal Volume and Google Drive, and write the **Datasheet** noting known gaps (e.g., MeDIC v1.0 flattening context, SIDEKICK lacking frequencies). | **`T2`** *(datasheet: `[ANY]`)* | M1.1–M1.5 | Frozen `v2.0` release |

---

### Track 2: Deep Learning Core — The Negative-Sampling Paradox (Weeks 1–2)
*Owner: **`T1`** (AI Pro Colab A100-40GB / L4, plus Modal burst containers for promoted runs).*  
*Compute Discipline: **Two-stage funnel.** Screen all hyperparameters on **1 seed + `RotatE` + `cold-drug-tanimoto`**. Promote only winning/frontier configs to **3–5 seeds** and the second backbone (`ComplEx`).*

| ID | Task | Owner | Blocking / Dependencies | Deliverable |
| :--- | :--- | :--- | :--- | :--- |
| **M2.1** | Refactor KGE trainer in PyTorch/PyKEEN to support: **full checkpointing every epoch** (weights + optimizer + scheduler + RNG state to Google Drive), **per-relation loss & gradient-norm logging** (`L_BG`, `L_IND`, `L_CONTRA`), and **validation early stopping on ranking metrics** (`Hits@10` / `MRR` + `Polarity AUROC`, or Pareto checkpoint)—*never on aggregate validation loss*. **Day 2 Gate:** Run 1 epoch on `L4`/`A100` to log wall-clock + CCU/hr before launching any sweep. | **`T1`** | Mock fixture M0.5 (swap to `v2.0` at M1.7) | Clean `train_kge.py` + CCU benchmark note |
| **M2.2** | **Backbone & Scoring-Head Ablation** (`warm` & `cold-drug-tanimoto` splits; commit to **`RotatE` + `ComplEx`** — not `TransE`): compare `f(u, IND, d)`, `f(u, IND, d) - f(u, CONTRA, d)`, and **dual-relation heads** $p(\text{drug} \mid \text{disease}, r)$ using **`SLCWA` negative sampling** (commit to `SLCWA` rather than 96k-node `LCWA` to keep memory/time bounded). | **`T1`** | M2.1, M1.7 | `results/kge_heads/` |
| **M2.3** | **Negative-Sampling Paradox Grid** (Stage 1: 1 seed on `RotatE` `cold-drug-tanimoto`; Stage 2: 3–5 seeds on promoted configs): test (a) uniform random, (b) **Phase 1 anchor** (`α = 0.50` applied *globally* across all batches vs. *only inside `L_IND`*), (c) mixed hard-negative fraction `α ∈ {0.05, 0.15, 0.25, 0.50}` with static vs. dynamic per-step resampling (Abo-Dahab et al., 2026), (d) degree-based hard negatives (Comic; Aamer et al., 2025), and (e) PU-style selective sampling (Nguyen et al., 2026). | **`T1`** *(promoted seeds: Modal burst)* | M2.1, M1.7 | `results/neg_sampling_grid/` |
| **M2.4** | **Proposed DL Method (Lightweight Fix):** Implement and ablate a **decoupled, relation-balanced curriculum loss**: $$\mathcal{L} = \mathcal{L}_{\text{BG}} + \lambda_{\text{IND}}\,\mathcal{L}_{\text{IND}} + \lambda_{\text{CONTRA}}\,\mathcal{L}_{\text{CONTRA}}$$ keeping **`L_BG`** active so cold-start drugs retain gene/phenotype neighborhood gradients, using `NSSALoss` (or margin loss—keep fixed across M2.3–M2.4), and applying curriculum `α(t)` **only** to `CONTRAINDICATION` negatives inside `L_IND` with separate normalization. | **`T1`** | M2.1, M2.3 | `Our Proposed Fix` row in main table |
| **M2.5** | **Inductive Cold-Start Neural Baseline:** PyTorch **Two-Tower MLP** for `cold-drug-*` and `double-cold`: drug tower takes `morgan_fp_1024` + `target_action_vec`; disease tower takes **`gene_indices`/`gene_vals` multi-hot projection** (NOT transductive `RotatE` embeddings). Train with **3-way multi-task sampling** (`IND vs. unknown` and `CONTRA vs. unknown` heads) so `Hits@10` on unknown drugs stays meaningful. *(Optional `[ANY]`: LightGBM/XGBoost tabular sanity check labeled non-DL.)* | **`T1`** *(GBDT: `[ANY]`)* | M1.5, M1.7 | `results/inductive_twotower/` |
| **M2.6** | **Representation & Confounder Diagnostics:** (a) plot `L_BG`, `L_IND`, `L_CONTRA` over epochs; (b) plot entity embedding norm vs. **training-graph degree**; (c) plot predicted score vs. **training `CONTRAINDICATION` count** + evaluate a simple *contra-count prior baseline* (tests Phase 1's concern about contraindication-prone drugs); (d) measure cosine/angular distance between `INDICATION` and `CONTRAINDICATION` vectors (*polarity drift*; Mottaqi et al., 2026). | **`T1`** *(plotting: `[ANY]`)* | M2.2–M2.4 | Diagnostic figures for DL report |
| **M2.7** | *(Optional Stretch, Hard $3 Cap)* Smoke-test official `BioPathNet` code (`github.com/emyyue/BioPathNet`) on a slimmed drug–gene–disease slice on Modal A100-40GB. Abort cleanly if OOM. | **`T1`** | M1.7 | Reference row or documented OOM note |

---

### Track 3: Symbolic Check, Multi-Model LLM Probe & Common-Support Eval (Weeks 1–3)
*Owner: **`T3`** (Shared Modal `$30/mo` vLLM + laptop/Free Colab).*

| ID | Task | Owner | Blocking / Dependencies | Deliverable |
| :--- | :--- | :--- | :--- | :--- |
| **M3.1** | Build **common-support evaluation harness** (`eval_harness.py`): outputs **filtered `Hits@10`** (masking other known positives), `Harm@10` (reported on both per-model coverage and common-support pool), `Matched-pair acc.`, `Polarity AUROC`, **both** disease and drug coverage columns, **macro-F1/AUPRC** across safety tiers (using thresholds fit strictly on `cal`), **confusion matrices**, and **ordinal harm penalty** (fixed weights: `contraindication_abs/withdrawn = 3`, `contraindication_rel/warning_boxed = 2`, `adr_signal = 1`, `unknown = 0`). Exclude `dual_polarity_overlap` from all denominators. | **`T3`** | Mock fixture M0.5 | Reusable `eval_harness.py` |
| **M3.2** | Implement **statistical protocol**: disease-level bootstrap 95% CIs (paired permutation tests for cross-model differences + Benjamini–Hochberg correction) reported **separately** from across-seed mean ± SD *(do not bootstrap over 3 seeds)*. | **`[ANY]`** | M3.1 | `stats.py` + unit tests |
| **M3.3** | Implement **KEGG directed signed-path symbolic baseline** (DeepEvidence-style; Wang et al., 2025): multiply `+1` (activation) / `-1` (inhibition) along drug→gene→disease paths on the KEGG-covered subset to test explicit sign composition vs. uncomposed `RotatE typed`. | **`T3`** *(or `[ANY]`)* | M1.7 | Symbolic reference slice |
| **M3.4** | Build **Modal `vLLM` scoring script** with prefix caching: `log P(Yes) - log P(No)` (verify exact token IDs for `"Yes"`/`" Yes"` and suppress `<think>` tags per model), **drug-name masking** (replace drug name, brand names, salts, codes, and direct drug-name synonyms with `DRUG_X42` while **preserving target genes/mechanisms**), 2–3 prompt templates, and **natural-language coherent path prompts** (Y-Mol / K-Paths style; Ma et al., 2024; Abdullahi et al., 2025). **Day 1 setup:** verify HuggingFace gated access and prompt formatting for `TxGemma-27B` before scheduling Modal GPU runs. | **`T3`** | M0.5 | `modal_llm_probe.py` |
| **M3.5** | Run **3-model full-precision LLM control probe** on a **fixed stratified slice (`N = 500–800` pairs**, balanced across `is_reachable_but_invalid` and `is_rare_disease`) to stay inside `$6–$10` Modal budget: e.g., `Qwen3-8B`, a second 7–9B instruction/biomedical model, and a 27B–32B model in BF16/FP8 on L40S/A100-80GB. Run all 6 regimes (`zero-shot`, `undirected`, `signed`, `shuffled`, `random text`, `name-masked`) with 1 canonical template; run the 2–3 template sensitivity check only on `zero-shot`, `signed`, and `name-masked`. | **`T3`** | M3.4, M1.7 | `results/llm_probe/` |

---

### Track 4: Synthesis, Figures & Paper Writing (Week 3–4)

| ID | Task | Owner | Blocking / Dependencies | Deliverable |
| :--- | :--- | :--- | :--- | :--- |
| **M4.1** | Generate final camera-ready figures directly from locked CSVs: (1) `Hits@10` vs. `Polarity AUROC` Pareto front, (2) Negative-Sampling Paradox heatmap (`α` × strategy, global vs. `L_IND`-only), (3) per-relation loss curves (`L_BG`, `L_IND`, `L_CONTRA`) + contra-count diagnostic, (4) LLM masked vs. unmasked paired forest plot, (5) degree-stratified AUROC diagnostic. | **`[ANY]`** | M2.6, M3.1, M3.5 | `figures/*.pdf` |
| **M4.2** | Write **§1 Intro, §2 Related Work table** (contrasting *FLASH*, *MolBioKG*, *BioPathNet*, *Beyond Reachability*, *K-Paths*, *DrEval*), **§3 Benchmark v2 + Datasheet**, and **§7 Limitations**. | **`T2` + `[ANY]`** | M1.7 | Draft Markdown/LaTeX |
| **M4.3** | Write **§4 DL Methods, Proposed Curriculum Loss & Training Diagnostics** and **§5–6 Ablation Results**. | **`T1` + `T3`** | M2.6, M3.5, M4.1 | Complete paper draft |
| **M4.4** | **Citation & Reproducibility Audit:** Verify every primary PDF/DOI (especially 2025–2026 preprints summarized via Asta; fix Phase 1's truncated DOI on Huang et al., 2024 `10.1038/s41591-024-03233-x`), standardize spelling (`RotatE`, `Mottaqi`), and run end-to-end `make reproduce` check. | **`[ANY]`** | M4.3 | Submission-ready repo & PDF |

---

## 5. Timeline & Minimal Sync Milestones

* **Day 1 Kickoff (30 min):** Tag Phase 1 repo `v1/`, freeze 7-file `schemas.py` (`M0.5`), run `M0.0` artifact check, verify HF gated access (`M3.4`), create shared Modal workspace & Volume, assign `M0.1–M0.4`.
* **Day 2 Compute Gate:** `T1` benchmarks 1 epoch of `train_kge.py` on Colab `L4`/`A100` (wall-clock + CCU/hr) and confirms full optimizer/RNG checkpoint resume.
* **End of Week 1 Sync (Gate 1):** `T2` freezes and uploads `Benchmark v2.0` (`M1.7`). `T1` and `T3` confirm `train_kge.py`, `eval_harness.py`, and `modal_llm_probe.py` pass smoke tests on `mock_v2`.
* **End of Week 2 Sync (Gate 2):** `T1` completes Stage 1 screening + Stage 2 promoted multi-seed runs + diagnostics (`M2.2–M2.6`). `T3` finishes Modal `vLLM` probe (`M3.5`) and KEGG check (`M3.3`).
* **End of Week 3 (Gate 3):** All tables generated on exact common support via `eval_harness.py`. Figures locked (`M4.1`), paper draft complete (`M4.2–M4.3`).
* **Week 4 Buffer:** Citation audit (`M4.4`), DL course slide deck (20% problem/setup, 40% DL training/loss/representations, 40% ablations/LLM controls), and final rehearsal.

---

## 6. Key References to Cite (Verify Primary PDFs Before Submission)

**Core Benchmark & Leakage Controls**
* **Brown, A. S., & Patel, C. J. (2017).** *A standard database for drug repositioning (repoDB).* Scientific Data.
* **Bernett, J., et al. (2025).** *From Hype to Health Check: Critical Evaluation of Drug Response Prediction Models with DrEval.*
* **Guo, R., et al. (2025).** *UMAP-based clustering split for rigorous evaluation of AI models for virtual screening on cancer cell lines.*
* **Abou-Abbas, L., et al. (2026).** *Protein and ligand novelty in drug-target interaction prediction.*
* **Briere, G., et al. (2026).** *Benchmarking the impact of data leakage on the performance of knowledge graph embedding models for biomedical link prediction.*
* **Furukawa, et al. (2025).** *Artificial Intelligence in Drug Discovery and Development: Raising Quality per Decision.*
* **Wei, et al. (2025).** *KG-bench: benchmarking graph neural network algorithms for drug repurposing.*

**Safety Resources & Ontologies**
* **Ashhad, et al. (2025).** *SIDEKICK: A Semantically Integrated Resource for Drug Effects, Indications, and Contraindications.*
* **Halip, L., et al. (2023).** *Exploring DrugCentral: from molecular structures to clinical effects.*
* **Kuhn, M., et al. (2015).** *The SIDER database of drugs and side effects (SIDER 4).* *(Auxiliary `adr_signal` only.)*
* **Gaulton, A., et al. (2016) / Griesenauer, et al. (2019).** *ChEMBL / WITHDRAWN database.*
* **Königs, C., et al. (2022).** *The heterogeneous pharmacological medical biochemical network PharMeBINet.*
* **Parekh, et al. (2026).** *Condition-Gated Reasoning for Context-Dependent Biomedical Question Answering.*

**Models, Negative Sampling & Sign-Aware KGs**
* **Sun, Z., et al. (2019).** *RotatE: Knowledge Graph Embedding by Relational Rotation in Complex Space.* ICLR.
* **Huang, K., et al. (2024).** *A foundation model for clinician-centered drug repurposing (TxGNN).* Nature Medicine, 30(12), 3601–3613. DOI: `10.1038/s41591-024-03233-x`.
* **Hu, et al. (2024 / 2026).** *BioPathNet: Enhancing Link Prediction in Biomedical Knowledge Graphs through Path Representation Learning.*
* **Aamer, et al. (2025).** *Comic: explainable drug repurposing via contrastive masking for interpretable connections.*
* **Abo-Dahab, et al. (2026).** *Pharmacology knowledge graphs enable drug repurposing without chemical structure information.*
* **Nguyen, et al. (2026).** *A two-stage framework with contrastive representation learning for drug-disease association prediction under positive-unlabeled learning.*
* **Sheng, et al. (2026).** *Metapath2vec and attention-driven heterogeneous graph learning for prioritizing TCM-derived small molecules.*
* **Mottaqi, et al. (2026).** *FLASH: A Scalable Sign-Aware Multi-Omics Knowledge Graph Foundation Model for Mechanistic Drug Action and Clinical Response Predictions.*
* **Wang, et al. (2025).** *DeepEvidence: Empowering Biomedical Discovery with Deep Knowledge Graph Research.*

**Multi-Hop Reasoning & LLM+KG Controls**
* **Zhang, et al. (2026).** *MolBioKG: Grounding Out-of-Graph Molecules in Biomedical Knowledge Graphs via Multi-Resolution Structural Anchoring.*
* **Ling, et al. (2026).** *Beyond Reachability: A Relation-Semantic Reasoning Framework for Biomedical Multi-hop QA.*
* **Ma, et al. (2024).** *Y-Mol: A Multiscale Biomedical Knowledge-Guided Large Language Model for Drug Development.*
* **Abdullahi, et al. (2025).** *K-Paths: Reasoning over Graph Paths for Drug Repurposing and Drug Interaction Prediction.*