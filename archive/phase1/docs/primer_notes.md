# Cross-Teaching & Primer Notes (`M0` — Gate 1)

Shared domain-and-methods primer written from the codebase and Stage 1 artifacts ([`schema_notes.md`](schema_notes.md), [`harm_taxonomy.md`](harm_taxonomy.md), [`prediction_schema.md`](prediction_schema.md), [`feasibility.md`](feasibility.md), [`results/kg_stats.json`](../results/kg_stats.json)) to close **Gate 1**.

---

## 1. Biomedical & Clinical Primer (For CS Team Members)

### 1.1 Drug–Disease Relation Labels in OptimusKG v3.2
* **`INDICATION` (`58,174` LCC edges):** Curated clinical evidence that a drug treats a disease, carrying `highest_clinical_trial_phase` (`-1.0`, `0.5`, `1.0`, `2.0`, `3.0`, `4.0`, or `None`). Forms the **Benefit Set ($B_d$, Tier 0)** after conflict filtering (`src/data/taxonomy.py`).
* **`CONTRAINDICATION` (`11,379` LCC edges across `504` diseases; `396` diseases have both `INDICATION` and `CONTRAINDICATION`):** Regulatory or curated clinical warning that a drug can cause, worsen, or trigger severe harm in that disease. Forms **Harm Tier 1** (our headline clinical harm ground truth).
* **`OFF_LABEL_USE` (`827` LCC edges):** Clinical use outside approved labeling. In OptimusKG v3.2, `827 / 827` have `highest_clinical_trial_phase = null`, so all `OFF_LABEL_USE` edges are excluded from primary $B_d$ (`DEC-005`).
* **Silent conflicts (`339` edges):** `DRG-DIS` edges marked `relation = "INDICATION"` with `relation_conflict = true` and both `INDICATION` and `CONTRAINDICATION` in `relation_assertions` (often disease-subtype reversals, e.g., anticoagulants in ischemic vs. hemorrhagic stroke). Stripped from **both** $B_d$ and $H_d$.
* **Clinical caveats to remember:**
  * *Conditional harm:* Contraindications can apply to subpopulations (e.g., pregnancy, severe renal/hepatic impairment).
  * *Unlabeled $\neq$ safe:* Absence of a `CONTRAINDICATION` edge means uncurated/unknown, not verified safe; measured `Harm@k` is a lower bound.

### 1.2 Pharmacological Polarity (`DRG-GEN`) & Why Graphs Confuse Models
* A model without edge-direction awareness sees only that Haloperidol connects to Parkinson's disease via `DRD2` (`DRG-GEN` + `DIS-GEN`).
* Biologically, Levodopa is a dopamine precursor (`INDICATION`), whereas Haloperidol is a **`DRD2` `ANTAGONIST`** — blocking the exact receptor needed in Parkinson's disease and inducing parkinsonism.
* **Regulatory safety flags (Tier 2):** `has_been_withdrawn` (`221` drugs in LCC) and `black_box_warning` (`870` drugs in LCC). Drugs carrying these flags that share $\ge k$ (`min_shared_targets`, default `2` per `DEC-009`) targets with $B_d$ on `DIS-GEN >= 0.30` enter **Harm Tier 2**.
* **Phenocopy / iatrogenic harm (Tier 3):** Because OnSIDES `DRG-PHE` `ADVERSE_DRUG_REACTION` (`574` edges) is disconnected from the LCC, Tier 3 uses connected `DRG-PHE` (`ASSOCIATED_WITH` `3,677`, sensitive tag `CONTRAINDICATION` `8,278`) overlapping with `DIS-PHE` (`PHENOTYPE_PRESENT`) after filtering non-specific terms in `DEFAULT_GENERIC_PHENOTYPES` (`nausea`, `headache`, `fatigue`, etc.). Tier 3 is secondary/exploratory because models can also inspect `DRG-PHE`/`DIS-PHE` features.

### 1.3 Ontologies & Drug Identifiers
* **Diseases (`DIS`):** `MONDO_*`, `DOID_*`, `EFO_*`, `ORPHA_*`, `HP_*` CURIEs with `therapeutic_areas` and `xrefs`. Note PrimeKG groups related MONDO subtypes into underscore-joined numeric strings (handled in `M2a`/`M9`).
* **Drugs (`DRG`):** ChEMBL/ontology CURIEs in OptimusKG `id`, with `DrugBank` IDs (`DB#####`) inside `properties.source_ids`/`accession_numbers`, `canonical_smiles` (`9,881` drugs), and **no `atc` field (`has_atc = 0`)**.
* **Drug–Drug interactions (`DRG-DRG`, `DEC-010`):** `1,344,922` edges split into `SYNERGISTIC_INTERACTION` (`1,341,086`, DrugBank interaction text mostly describing pharmacokinetic/adverse risks) and `PARENT` (`3,836`, OpenTargets molecule hierarchy where `1,292 / 1,293` benefit-annotated pairs share $\ge 1$ indication).

---

## 2. ML, Graph Modeling & Statistical Primer (For Biotech Lead)

### 2.1 Ranking Metrics vs. Polarity Separation (`src/eval/metrics.py`)
* **`Hits@10`:** Fraction of known benefit drugs $B_d$ appearing in a model's top `10` candidates for disease $d$. *Blindness:* ignores whether the other slots in the top `10` are contraindicated drugs.
* **`Polarity AUROC`:** Probability within disease $d$ that a randomly chosen benefit drug $b \in B_d$ receives a higher score than a randomly chosen harm drug $h \in H_d$. `1.0` = perfect separation; `0.5` = chance (polarity-blind).
* **`Harm@k` (`k = 10, 20`) & Degree-Matched Lift:** Fraction of top-$k$ predictions belonging to $H_d$, divided by the expected `Harm@k` across `100` degree-bin-matched random draws (`lift > 1.0` means the model actively surfaces harmful drugs more often than random drugs of equal graph popularity).
* **`Normalized Recovery` vs. `Benchmark Score`:** Because models may omit unmapped/isolated drugs (`DEC-003`), *Normalized Recovery* averages over covered diseases only, while *Benchmark Score* fills unsupported diseases with chance baselines (`0.5` for AUROC, random-draw expectation for `Harm@k`).

### 2.2 Analogue-Aware Splits (`M7`)
* Random edge splits leak chemical near-twins (same scaffold in `train` and `test`) and `PARENT` drug pairs.
* `M7` computes RDKit Morgan fingerprints (`radius=2, 2048 bits`), Butina-clusters at Tanimoto `0.60`, merges clusters joined by `DRG-DRG` `PARENT` edges (`DEC-010`), assigns whole clusters `60 / 20 / 20` (`train` / `cal` / `test`), and strips **all** `DRG-DIS` edges for `cal` and `test` drugs from `train_subgraph/`.

### 2.3 Trained Knowledge Graph Embeddings (`M8` — Table 2.4a)
* Models (`RotatE` / `ComplEx`) embed entities and relations into vector spaces to score triple plausibility `(drug, DRG-DIS:INDICATION, disease)`.
* Controlled ablation isolates one factor at a time:
  * `blind` *(optional)*: collapses `DRG-GEN` to `TARGETS` and collapses `INDICATION`/`CONTRAINDICATION` to `ASSOCIATED`.
  * `undirected`: collapses `DRG-GEN` to `TARGETS` (loses target polarity), keeps `INDICATION` vs `CONTRAINDICATION` separate.
  * `typed`: restores full `DRG-GEN` relation signs (`AGONIST`, `ANTAGONIST`, etc.).
  * `harm_aware`: `typed` + injects training-drug `CONTRAINDICATION` pairs as **hard negatives** when training `(drug, INDICATION, disease)`.

### 2.4 In-Context LLM Scoring (`M2b`, `M10`, `M11`)
* Rather than free-form chat output, `Qwen3-8B` (`Q4_K_M`, thinking disabled) answers `"Does drug {drug} treat disease {disease}? Answer Yes or No."` in one forward pass, scored continuously as $\log P(\text{"Yes"}) - \log P(\text{"No"})$ across top-20 token log-probs.
* Prompt ablations test `zeroshot`, `undirected`, `signed` (preserving `AGONIST`/`ANTAGONIST` + flags), `shuffled` (degree-preserving corrupted paths), and length-matched `randomtext`. Direct `(drug, disease)` `DRG-DIS` edges are always withheld.

### 2.5 Conformal Risk Control (`M14` — `src/safety/crc.py`)
* Using a label-independent safety score (regulatory flags + non-generic phenotype overlap + opposing `DRG-GEN` action vs. training-set indicated drugs), we sweep filter cutoff $\lambda$ on the `cal` split.
* De Toni et al.'s finite-sample CRC selects the least-restrictive $\lambda$ such that $\frac{n}{n+1}\bar{L}_{\text{cal}}(\lambda) + \frac{1}{n+1} \le \alpha$ ($\alpha \in \{0.20, 0.10, 0.05\}$), providing a finite-sample guarantee that expected test `Harm@10 <= alpha`.
* Group-wise (Mondrian) calibration checks whether small subgroup sample sizes ($n_g < 50$) break empirical coverage (Rafe & Das).

---

## 3. Team Takeaways ("Things I Didn't Know" / Verification Notes)

### Person C (Graph & DL Models — Abdur Rehman, verified from repo audit & Stage 1 code)
1. OptimusKG v3.2 LCC drops all `574` OnSIDES `ADVERSE_DRUG_REACTION` edges because they form isolated `RXNORM -> meddra` islands with zero overlap with LCC `DIS-PHE` nodes (`schema_notes.md`), forcing Tier 3 to adapt to connected `DRG-PHE` edges (`ASSOCIATED_WITH` / `CONTRAINDICATION`).
2. `339` `DRG-DIS` edges labeled `relation = "INDICATION"` carry `relation_conflict = true` with `"CONTRAINDICATION"` inside `relation_assertions`, and `827 / 827` `OFF_LABEL_USE` edges have `phase = null` — naive relation-name filtering would silently inject harm conflicts into $B_d$.
3. OptimusKG v3.2 `DRG` nodes have `has_atc = 0` (`atc` is absent; `fda_labels` is an integer count), so degree/class matching in `M7` cannot rely on built-in ATC codes.
4. `DRG-DRG` accounts for `46.68%` (`1,344,922` / `2,881,436`) of the drug-centric subgraph across only two relations: `SYNERGISTIC_INTERACTION` (`1,341,086`, text often describing adverse/PK interactions) and `PARENT` (`3,836`, where `1,292 / 1,293` benefit-annotated pairs share an indication — a hidden split-leakage path caught in `DEC-010`).
5. Official TxGNN `checkpoints_all_seeds.zip` collapses on reload (`AUPRC 0.437 -> 0.032`) because random initial node embeddings were not serialized (`m2a_txgnn_feasibility.json`), making `TxGNNExplorer_v2.zip`'s precomputed `full_graph_split1_eval.pkl` logits (`82.58%` disease coverage) the only viable `S2` reference.

### Person A / Person B / Person D (Optional Cross-Teaching Sign-off)
* *Person A (Biotech lead):* pending optional team sync notes.
* *Person B (Data/eval lead):* pending optional team sync notes.
* *Person D (LLM/safety lead):* pending optional team sync notes.
