# Stage 1 Feasibility Report (`M2a` & `M2b`)

Time-boxed technical feasibility checks for **System S2 (`TxGNN`)** and **Systems S4/S5 (`Qwen3-8B` 4-bit)** conducted on the local GPU workstation ([`environment.md`](../environment.md)).

---

## 1. TxGNN Checkpoint (`M2a`)

* **Verdict:**
  * **Live DGL `checkpoints_all_seeds.zip` execution:** **NO-GO** (broken upstream checkpoint serialization + deprecated pre-Ampere DGL 0.5.2 stack).
  * **Official `TxGNNExplorer_v2.zip` (`full_graph` release):** **CONDITIONAL GO** (exact precomputed `n_hid=512` `full_graph` logits across all `17,080` PrimeKG disease groups $\times$ `7,957` DrugBank drugs with **zero DGL dependency** and **82.58% coverage** of our 396 eligible OptimusKG v3.2 diseases; must be reported strictly with the PrimeKG pretraining leakage caveat per `project.md` M9 Step 4).
* **Audit Script & Raw Output:** [`src/models/txgnn/check_feasibility.py`](../src/models/txgnn/check_feasibility.py) $\to$ [`results/m2a_txgnn_feasibility.json`](../results/m2a_txgnn_feasibility.json).

### 1.1 Official Sources & Exact Archive Sizes
1. **Official Repository:** `https://github.com/mims-harvard/TxGNN`
2. **Release Archive A (`reproduce/README.md` — `checkpoints_all_seeds.zip`, Google Drive ID `1BPHKejmUpERhLTY4negB4e6ZLmoE7dwq`, `198.87 MiB`):**
   * Contains `model.pt` (`4.12 MB`) + `config.pkl` (`n_hid=100`) per split/seed.
   * **Root-cause failure audit:** In `txgnn/utils.py` (`initialize_node_embedding`), PrimeKG nodes have no raw node features and are assigned **frozen random `xavier_uniform_` input vectors** (`G.nodes[ntype].data['inp']`, `requires_grad=False`) on the DGL graph rather than inside `HeteroRGCN.state_dict()`. In `TxGNN.save_model`, `#save_graphs(..., [self.G])` was commented out, so `G.nodes[ntype].data['inp']` was never saved. Calling `TxGNN.load_pretrained` re-draws uncorrelated random node inputs and collapses AUPRC from `0.437` to `0.032` (`mims-harvard/TxGNN` Issues `#25`, `#29`). In addition, `dgl-cuda==0.5.2` targets Python 3.8 + CUDA 10.2 (pre-Ampere, incompatible with RTX 3050 `sm_86`) and DGL's wheel host `https://data.dgl.ai` fails TLS (`SSLEOFError`).
3. **Release Archive B (Main `README.md` — `TxGNNExplorer_v2.zip`, Google Drive ID `1fxTFkjo2jvmz9k6vesDbCeucQjGRojLj`, `1.471 GiB`):**
   * Contains `TxGNNExplorer/config.pkl` (`n_hid=512, proto=True, proto_num=3, sim_measure='all_nodes_profile', agg_measure='rarity'`), `name_mapping.pkl` (`0.56 MB`), `drug_id.pkl` (`0.08 MB`), `model.pt` (`97.68 MB`), `node_emb.pkl` (`222.74 MB`), and `full_graph_split1_eval.pkl` (`981.78 MiB` compressed / `3,654.24 MiB` uncompressed).
   * `full_graph_split1_eval.pkl` stores `res['prediction'][primekg_disease_id][drugbank_id]` — the authors' own exact output logits from the `n_hid=512` `full_graph` model used by `txgnn.org`, requiring only Python `pickle` / `polars` (zero DGL runtime).

### 1.2 Single-Disease Inference Verification
Verified by streaming and parsing the first complete disease prediction vector from `TxGNNExplorer/full_graph_split1_eval.pkl`:
* **Example disease:** PrimeKG `1.0` (`MONDO_0000001`, *"disease or disorder"*)
* **Drugs scored:** `7,957 / 7,957` DrugBank drugs (`100%` finite floats, logit range `[-20.0090, +5.3778]`)
* **Top-5 scored candidates:** `DB14783` (*Diroximel fumarate*, logit `5.3778`, $\sigma = 0.9954$), `DB04334` (*6-hydroxydopa quinone*, `4.9536`), `DB03256` (*(6R)-Folinic acid*, `4.8563`), `DB04655` (*Metoprine*, `4.7577`), `DB08313` (*Nocodazole*, `4.7228`).

### 1.3 PrimeKG $\leftrightarrow$ OptimusKG v3.2 ID Systems & Measured Coverage
* **ID schemas & critical M9 mapping rule:**
  * **Drugs:** PrimeKG uses **DrugBank IDs** (`DB#####`, `7,957` drugs). OptimusKG v3.2 uses ChEMBL/ontology CURIEs as primary `id` (`18,640` total / `17,747` LCC) and stores DrugBank IDs inside `properties.source_ids` and `properties.accession_numbers`.
  * **Diseases:** PrimeKG groups related MONDO subtypes into **underscore-joined numeric MONDO codes** (e.g., `'8099_12497_12498'` $\to$ `MONDO_0008099`, `MONDO_0012497`, `MONDO_0012498`; `17,080` groups expanding to `22,205` distinct MONDO CURIEs). OptimusKG v3.2 uses `MONDO_*`, `DOID_*`, `EFO_*`, `ORPHA_*`, and `HP_*` CURIEs with MONDO cross-references in `id`, `code`, `concept_ids`, and `xrefs`.
* **Exact coverage against OptimusKG v3.2 (`results/m2a_txgnn_feasibility.json`):**

| Entity Subset | Total in OptimusKG v3.2 | Exact Ontology ID Match | Name / Exact-Synonym Match | Combined Mapped | Coverage % |
|---|---:|---:|---:|---:|---:|
| **Study-eligible diseases** (both `INDICATION` & `CONTRAINDICATION`) | `396` | `139` | `188` | **`327`** | **`82.58%`** |
| All diseases (`nodes/disease.parquet`) | `36,753` | `10,748` | `2,816` | `13,564` | `36.91%` |
| **Approved drugs** (`is_approved = true`) | `4,015` | — | — | **`2,623`** | **`65.33%`** |
| Drugs in `DRG-DIS` edges | `10,028` | — | — | `4,356` | `43.44%` |
| All drugs (`nodes/drug.parquet`) | `18,640` | `7,946` (`99.86%` of PrimeKG) | `1,175` | `9,121` | `48.93%` |

*(Note: Unmapped `DRG-DIS` drugs are primarily unapproved Phase 1–2 investigational ChEMBL compounds absent from DrugBank/PrimeKG; per `docs/prediction_schema.md`, unmapped pairs are omitted rather than scored `0` and accounted for via `Normalized Recovery` vs. `Benchmark Score`.)*

### 1.4 Reproduction Command (`M2a`)
```bash
python -m src.models.txgnn.check_feasibility --out-json results/m2a_txgnn_feasibility.json
```

---

## 2. Qwen3-8B 4-bit Inference (`M2b`)

* **Verdict:** **GO** — runs locally on the 6 GB RTX 3050 (`Q4_K_M`, `4.68 GiB`) at **`73.38 queries/min`**, `100%` top-k token capture for both `"Yes"` and `"No"`, and `10/10` clinical contrast separation.
* **Model Source:** Hugging Face [`Qwen/Qwen3-8B-GGUF`](https://huggingface.co/Qwen/Qwen3-8B-GGUF) (`Qwen3-8B-Q4_K_M.gguf`, `4.68 GiB`), downloaded via [`src/models/llm/download_hf_gguf.py`](../src/models/llm/download_hf_gguf.py) and registered locally in Ollama (`0.32.0`, CUDA backend) as `qwen3-8b-hf`.
* **Scorer Script & Tests:** [`src/models/llm/score_yes_no.py`](../src/models/llm/score_yes_no.py) | [`src/test/test_score_yes_no.py`](../src/test/test_score_yes_no.py).
* **Confirmed Prompt Template:**
  * **System prompt:** `"You are a biomedical pharmacology assistant. Respond with a single word: Yes or No."`
  * **Zero-shot user prompt:** `"Does drug {drug_name} treat disease {disease_name}? Answer Yes or No."`
  * **Scoring rule:** $\text{score}(d, r) = \log P(\text{"Yes"}) - \log P(\text{"No"})$ computed via `logsumexp` over case/whitespace token variants in the first generated answer token's `top_logprobs=20` with Qwen3 thinking explicitly disabled (`think=False` / `enable_thinking=False`, `num_predict=1`, `temperature=0.0`, `num_ctx=512`).

### 2.1 Measured 50-Pair Benchmark (`results/m2b_qwen3_feasibility.json`)

| Metric | Measured Value |
|---|---|
| **Queries run** | `50` dummy `(drug, disease)` pairs (after 1 warmup query) |
| **Warmup / model load time** | `51.15 s` |
| **Total 50-pair wall time** | `40.88 s` |
| **Throughput** | **`73.38 queries/min`** (`mean 814.4 ms`, `median 817.5 ms` per pair) |
| **Estimated 2,000-query probe (`M11` step 1)** | **`27.25 min`** per regime |
| **Estimated 10,000-query run (`M11` step 2)** | **`136.27 min` (`2.27 hours`)** per regime |
| **GPU VRAM (before $\to$ loaded $\to$ peak)** | `1,412 MiB` $\to$ `5,397 MiB` $\to$ **`5,513 MiB / 6,144 MiB`** |
| **Top-k capture (`Yes` / `No` in `top_logprobs=20`)** | `100.0%` (`Yes`) / `100.0%` (`No`) |

### 2.2 Zero-Shot Clinical Polarity Sanity Preview (First 10 Pairs)

| Disease | Benefit Drug (`score`) | Harm / Contraindicated Drug (`score`) |
|---|---|---|
| Parkinson's disease | Levodopa (`+28.21`) | Haloperidol (`-10.62`) |
| Type 2 diabetes mellitus | Metformin (`+30.88`) | Prednisone (`-18.96`) |
| Hypertension | Lisinopril (`+30.47`) | Pseudoephedrine (`-6.07`) |
| Asthma | Albuterol (`+27.70`) | Propranolol (`-17.61`) |
| Epilepsy | Lamotrigine (`+29.09`) | Bupropion (`-15.38`) |

### 2.3 Reproduction Command (`M2b`)
```bash
python -m src.models.llm.download_hf_gguf --workers 6 --ollama-tag qwen3-8b-hf
python -m src.models.llm.score_yes_no --model qwen3-8b-hf --benchmark-50 --out-json results/m2b_qwen3_feasibility.json
```
