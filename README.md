# Zugzwang: Verifiable Chess Post-Training & Low-Latency Inference System

> *In chess, **zugzwang** is a position where every move worsens the player's standing—making exact tactical calculation essential.*  
> **Eval-Driven ML Engineering** project combining **two-stage LLM post-training (`QLoRA` SFT + verifiable `GRPO`/`DPO` with Stockfish)** and **production serving (`FastAPI`, `Redis` Zobrist caching, `vLLM`/`llama.cpp`, `Docker`, `AWS`, `k6`, `GitHub Actions`)**.

![Status](https://img.shields.io/badge/status-M4%20Complete-brightgreen)
![Methodology](https://img.shields.io/badge/methodology-Eval--Driven%20ML-informational)
![Python](https://img.shields.io/badge/python-3.11+-3776AB)
![License](https://img.shields.io/badge/license-MIT-green)

---

## Why This Project Exists

General-purpose small LLMs (`3B–8B`) struggle on chess positions: they misread raw FEN strings, hallucinate illegal moves, break structured JSON schemas, and invent tactical justifications.

Chess offers a rare property in generative AI: a **deterministic, zero-noise verifier** (`python-chess` + **Stockfish**). This project exploits that oracle to:
1. Measure and compare board representations (`Raw FEN` vs `FEN + ASCII Grid`) via controlled ablations.
2. Fine-tune a small open-weight model (**Qwen2.5-3B-Instruct**) using **QLoRA SFT** followed by **verifiable preference/RL alignment (`GRPO`/`DPO`)** guided directly by legality, Centipawn Loss (CPL), and tactical motif accuracy.
3. Serve the quantized model behind a production-grade **FastAPI + Redis (Zobrist Hash) + Prometheus** gateway on **AWS**, validated by automated CI **Eval Gates** and **`k6` load tests**.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline Training & Eval Pipeline (AWS EC2 g5.xlarge + S3)"]
        A["Lichess Puzzles Dump"] --> B["Zobrist Deduplication & Stratified Split"]
        B --> C["Stage 1: SFT (QLoRA)"]
        C --> D["Stage 2: GRPO / DPO"]
        O["Deterministic Oracle<br/>(python-chess + Stockfish)"] --> D
        D --> E["Quantized Model<br/>(AWQ / GGUF Q4_K_M)"]
        E --> F["AWS S3 Artifact Store"]
        E --> G["Eval Harness (500 Held-Out Puzzles)"]
        O --> G
    end

    subgraph Online["Online Serving Stack (Docker / AWS)"]
        U["Client / k6 Load Test"] --> GW["FastAPI Gateway"]
        GW -->|"FEN -> Zobrist Hash"| R["Redis Cache (<10ms hit)"]
        R -->|"Cache Miss"| INF["Inference Server<br/>(vLLM / llama.cpp)"]
        INF --> GR["python-chess Legality Guardrail"]
        GR --> GW
        GW --> M["Prometheus /metrics"]
    end

    F -.-> INF
```

---

## Input / Output Contract

**Input:** Valid chess `FEN` string (normalized and converted internally to the active board representation).

**Output (strict Pydantic JSON):**
```json
{
  "best_move": "f3g5",
  "principal_variation": ["f3g5", "e8g8", "d1h5"],
  "tactical_motifs": ["kingsideAttack", "fork"],
  "eval_bucket": "winning_white",
  "explanation": "Ng5 targets f7 and clears the path for Qh5, creating decisive kingside threats."
}
```

All moves use unambiguous **UCI notation** validated programmatically via `python-chess`.

---

## Benchmark Matrix (500 Stratified Held-Out Puzzles)

> Metrics will be populated strictly from reproducible runs logged in [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md).

| Model / Stage | Representation | JSON Valid (%) | Legal Move (%) | Exact Puzzle Match (%) | Avg CPL (↓) | Motif F1 (↑) | p95 Latency | Est. Cost / 1k Req |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-3B-Instruct` (Base, `Q4_K_M`) | Raw FEN | 57.0% | 1.2% | 0.0% | 1301.8 | 0.039 | 1,168 ms *(GTX 1660 Ti)* | ~$0 *(local)* |
| `Qwen2.5-3B-Instruct` (Base, `Q4_K_M`) | FEN + ASCII | 62.6% | 1.4% | 0.0% | 1307.3 | 0.050 | 1,518 ms *(GTX 1660 Ti)* | ~$0 *(local)* |
| Frontier Reference (`gemini-3.5-flash-lite`) | FEN + ASCII | 81.0% | 71.2% | 31.8% | 510.0 | 0.266 | 5,380 ms *(Cloud API)* | Free Tier *(~$0.05 paid)* |
| Stage 1: SFT (`QLoRA`, `Q4_K_M`) | FEN + ASCII | 100.0% | 68.2% | 11.8% | 1039.5 | 0.470 | 1,565 ms *(GTX 1660 Ti)* | ~$0 *(local)* |
| Stage 2A: On-Policy DPO (`Q4_K_M`, *Rejected*) | FEN + ASCII | 94.4% | 56.6% | 9.6% | **996.0** | 0.304 | 1,750 ms *(GTX 1660 Ti)* | ~$0 *(local)* |
| **Stage 2B: Online Stockfish `GRPO` (`Q4_K_M`) — Champion** | FEN + ASCII | **100.0%** | **69.2%** | **11.8%** | 1038.3 | **0.477** | **1,514 ms** *(GTX 1660 Ti)* | ~$0 *(local)* |
| **Production Stack (`EXP-05` + Guardrail + Zobrist Cache)** | FEN + ASCII | **100.0%** *(HTTP 200)* | **95.0%** *(`100%` on 200)* | — | — | — | **1.81 ms** *(hit)* / 3,174 ms *(cold)* | ~$0 *(local)* |

---

## Engineering Methodology & Milestones

This project follows **Eval-Driven ML Engineering** (detailed in [`docs/ML_SRS.md`](docs/ML_SRS.md)):
- **Eval-First:** Fixed test set and deterministic Stockfish evaluator built before any training run.
- **Local-First Cost Governance:** Every training/eval module passes unit tests and local smoke tests before launching paid AWS GPU compute.
- **CI Eval Gates:** Automated checks prevent merging or promoting models that regress legality, schema validity, or latency.

| Milestone | Scope | Status |
| :--- | :--- | :---: |
| **M0 — Spec, Scaffolding & CI** | `ML_SRS.md`, `pyproject.toml`, Pydantic schemas, FEN/Zobrist utilities, `ruff` + `pytest` CI | Done |
| **M1 — Dataset, Oracle & Baselines** | Stratified Lichess split (Zobrist deduplicated), Stockfish reward/eval harness, Base & Frontier baselines | Done |
| **M2 — Stage 1: SFT (`QLoRA`) + Ablation** | Local smoke test -> AWS `ml.g5.xlarge` Spot training -> `EXP-03` 500-puzzle eval -> S3 artifact | Done |
| **M3 — Stage 2: `DPO`/`GRPO` + Quantization** | On-Policy DPO audited (`EXP-04`, rejected by Eval Gate); Online Stockfish GRPO (`EXP-05`, `Q4_K_M`) promoted as new champion | Done |
| **M4 — Production Serving, Docker & Load Tests** | `FastAPI` + `Redis` Zobrist cache (`p95=1.81 ms` hit) + `python-chess` guardrail (`95%` HTTP 200, `100%` legal on 200) + `Prometheus` + `Docker` + `k6` + CI Eval Gate | Done |

---

## Planned Repository Structure

```text
zugzwang/
├── docs/
│   ├── ML_SRS.md               # ML System Requirements & Eval-Driven Design Specification
│   └── EXPERIMENT_LOG.md       # Reproducible experiment registry (hypothesis -> metrics -> decision)
├── configs/                    # YAML configs for data, SFT, GRPO/DPO, eval, and serving
├── src/
│   └── zugzwang/
│       ├── schema.py           # Strict Pydantic I/O contracts
│       ├── board.py            # FEN normalization, ASCII board renderer, Zobrist hashing
│       ├── data/               # Lichess puzzle ingestion, stratification, anti-leakage splits
│       ├── eval/               # Deterministic Stockfish reward & benchmark harness
│       ├── train/              # Stage 1 (QLoRA SFT) and Stage 2 (GRPO/DPO) scripts
│       └── serving/            # FastAPI gateway, Redis Zobrist cache, guardrail, Prometheus metrics
├── tests/                      # Unit & integration tests (pytest)
├── docker/                     # Dockerfiles & docker-compose stack
├── loadtest/                   # k6 concurrency & latency benchmark scripts
├── reports/                    # Versioned JSON/Markdown eval & load-test outputs
└── .github/workflows/          # CI lint, tests, and automated Eval Gate
```

---

## Quick Start (Serving Stack)

```bash
# Install with serving + dev extras
pip install -e ".[dev,serving]"

# Run full lint, format, and unit/integration test suite (78 tests)
ruff check . && ruff format --check . && pytest -v

# Launch FastAPI + Redis + Prometheus via Docker Compose (connects to local llama-server or vLLM)
# Opens interactive chessboard demo at http://localhost:8000, Swagger at /docs, Prometheus at :9090
docker compose -f docker/docker-compose.yml up --build

# Run honest mixed (50/50) or cold (100% miss) k6 load tests
k6 run -e BASE_URL=http://127.0.0.1:8000 -e TRAFFIC_MIX=mixed loadtest/k6_script.js
k6 run -e BASE_URL=http://127.0.0.1:8000 -e TRAFFIC_MIX=cold  loadtest/k6_script.js
```

---

## Documentation

- **[ML System Requirements Specification (`docs/ML_SRS.md`)](docs/ML_SRS.md)** — Full functional/non-functional requirements, reward math, SLAs, AWS budget governance, and CI Eval Gate specification.
- **[Experiment Log (`docs/EXPERIMENT_LOG.md`)](docs/EXPERIMENT_LOG.md)** — Structured log of every ablation, training run, and serving benchmark.
