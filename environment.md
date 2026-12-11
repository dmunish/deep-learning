# Compute & Software Environment (`M0`)

Recorded for reproducible execution of Stage 1 feasibility checks (`M2a`, `M2b`) and Stage 3 GPU runs (`M8`, `M9`, `M11`).

## 1. Local GPU Workstation (Primary Local Compute)

| Component | Specification |
|---|---|
| **OS** | Windows 10/11 (64-bit, WDDM) |
| **CPU** | 12 Logical Processors (x86_64) |
| **System RAM** | 16.0 GB (`15.80 GiB` usable) |
| **GPU** | **NVIDIA GeForce RTX 3050 6GB Laptop GPU** (Ampere, Compute Capability `8.6`) |
| **GPU VRAM** | `6,144 MiB` total (`~4,200–4,400 MiB` free under normal desktop load) |
| **NVIDIA Driver / CUDA** | Driver `621.47` (`NVIDIA-SMI 610.88`), CUDA UMD `13.5` |
| **Free Disk (`C:`)** | `~255 GB` |

## 2. Software & Runtime Versions

| Tool / Package | Version | Purpose |
|---|---|---|
| **Python** | `3.10.11` (64-bit, `.venv`) | Primary execution & testing environment |
| **Ollama (CUDA backend)** | `0.32.0` (`http://127.0.0.1:11434`) | 4-bit `Qwen3-8B` (`Q4_K_M`) inference with `think=False` and next-token `logprobs` (`M2b`, `M11`) |
| `polars` | `2.0.0` | Fast columnar KG & evaluation processing |
| `numpy` | `2.2.6` | Metric bootstrapping, degree-matched lift, numerical scoring |
| `pandas` | `2.3.3` | Tabular crosswalks & PrimeKG/TxGNN inspection |
| `scikit-learn` | `1.7.2` | Clustering & baseline diagnostics |
| `pytest` | `9.2.0` | Unit testing suite (`src/test/`) |
| `requests` | `2.34.2` | Ollama HTTP logprob client & Harvard Dataverse queries |
| `tqdm` | `4.70.1` | Progress tracking |

## 3. VRAM & Execution Constraints (6 GB RTX 3050 Notes)

* **Qwen3-8B (`Q4_K_M`, ~4.87 GiB weights):** Fits largely in the 6 GB RTX 3050 with automatic partial GPU/CPU layer split via Ollama's CUDA runner when context size is capped (`num_ctx=512` for zero-shot `M2b`; `num_ctx=2048` for KG-RAG `M11`) and `num_predict=1` + `think=False` is enforced so only a single forward pass is needed per `(drug, disease)` pair.
* **PyKEEN KGE (`M8`, RotatE/ComplEx dim 200–256 on ~2.88M edges):** Easily fits within 6 GB VRAM (`~1.5–2.5 GB` peak VRAM with batch size `1024–4096`).
* **CellGemma (`M15`, Optional 8B BF16 ~16 GB VRAM):** Exceeds 6 GB local VRAM in BF16; if pursued, requires Colab/cloud A100/L4 or 4-bit quantization.
