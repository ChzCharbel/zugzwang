# ML System Requirements Specification (ML-SRS)

**Project:** Zugzwang — Verifiable Chess Post-Training & Low-Latency Inference System  
**Version:** 1.0.0  
**Methodology:** Eval-Driven ML Engineering (EDD) + Local-First Cloud Execution  
**Target Roles Demonstrated:** Machine Learning Engineer (MLE) & Software Engineer (SWE)  
**Last Updated:** 2026-12-29

---

## 1. Purpose & System Overview

### 1.1 Problem Statement
Small open-weight LLMs (`3B–8B` parameters) are cost-effective and fast to self-host, but perform poorly zero-shot on structured tactical chess reasoning:
- Raw FEN strings suffer from poor subword tokenization and weak spatial awareness.
- Models frequently output illegal moves or broken continuations.
- Strict JSON schemas are violated under unconstrained generation.
- Explanations often hallucinate tactical motifs absent from the board.

### 1.2 System Objective
Build an end-to-end, reproducible ML and software engineering system that:
1. Post-trains a compact open-weight LLM (**Qwen2.5-3B-Instruct**) using a deterministic oracle (**`python-chess` + Stockfish**) via **Stage 1 QLoRA SFT** and **Stage 2 Verifiable Alignment (`GRPO` or `DPO`)**.
2. Proves measurable quality, latency, and cost improvements against both the base model and a frontier API baseline on a locked, leakage-free held-out benchmark.
3. Serves the quantized model in production behind a **Dockerized FastAPI + Redis (Zobrist hashing) + Prometheus** architecture deployed on **AWS**, validated with **`k6` load testing** and **GitHub Actions CI Eval Gates**.

### 1.3 Explicit Non-Goals (Scope Guardrails)
To maintain focus and finish within budget/timeline, this system will **not**:
- Compete with Stockfish on raw Elo playing strength (Stockfish is the verifier/oracle, not the opponent).
- Support full-game multi-turn chat history or chess variants (Chess960, Bughouse, etc.).
- Run an always-on AWS GPU instance 24/7 (GPU compute is strictly on-demand/ephemeral for training and load benchmarks).
- Build a heavy custom frontend UI beyond a minimal demo client or Swagger/OpenAPI interface.

---

## 2. Engineering Methodology (Eval-Driven Development)

Unlike traditional waterfall SRS workflows, ML systems fail silently without fixed evaluation contracts. This project enforces four strict operational rules:

1. **Eval-First Rule:** No model training is permitted until the locked `test` set (`500` stratified puzzles), Zobrist deduplication, and deterministic Stockfish benchmark harness are implemented, tested, and used to capture baseline metrics.
2. **Local-First Cloud Governance:** All data scripts, reward functions, prompt builders, and training loops must pass `pytest` and a local smoke test (`5–10` samples on CPU/GTX 1650 Ti) before launching any paid AWS GPU instance.
3. **Config-Driven Reproducibility:** Every run is parameterized by versioned YAML files under `configs/` with fixed random seeds, pinned dependency versions, and structured outputs saved in `reports/` + `docs/EXPERIMENT_LOG.md`.
4. **Git & CI Hygiene:**
   - `main` remains green at all times (`ruff` + `pytest`).
   - Features and experiments live on dedicated branches (`feat/<name>`, `exp/<name>`) and merge only after passing CI checks.

---

## 3. Data Contracts & Dataset Requirements

### 3.1 Input Specification
- **Canonical Input:** Standard 6-field chess FEN string (`piece placement`, `active color`, `castling`, `en passant`, `halfmove clock`, `fullmove number`).
- **Validation:** Must parse cleanly via `python-chess.Board(fen)` and represent a legal, non-terminal position (at least one legal move available).
- **Board Representation Ablation (`EXP-01`):**
  - *Variant A (`raw_fen`):* System prompt + raw FEN string + side to move.
  - *Variant B (`fen_plus_ascii`):* System prompt + raw FEN + 8×8 labeled ASCII board (`a–h`, `1–8`) + explicit piece/turn summary.
  - The higher-performing representation in M1/M2 becomes the locked production prompt template.

### 3.2 Output Specification (Strict JSON Contract)
The model and serving API must conform to the following Pydantic schema:

| Field | Type | Constraints |
| :--- | :--- | :--- |
| `best_move` | `string` | Valid 4–5 char UCI move (e.g., `e2e4`, `e7e8q`), legal in the input FEN |
| `principal_variation` | `list[string]` | 1 to 3 UCI moves starting with `best_move`, sequentially legal on the board |
| `tactical_motifs` | `list[string]` | 1 to 4 motif tags drawn from a controlled vocabulary mapped from Lichess themes |
| `eval_bucket` | `enum` | One of: `winning_white`, `advantage_white`, `equal`, `advantage_black`, `winning_black` |
| `explanation` | `string` | Concise tactical explanation (`15–300` chars), free of markdown wrappers |

### 3.3 Dataset Sourcing, Stratification & Anti-Leakage
- **Source:** Official Lichess Open Puzzle Database (`lichess_db_puzzle.csv.zst`).
- **Target Subset Size:** `25,000–40,000` puzzles total (selected deterministically with fixed seed).
- **Stratification:** Balanced across 4 Elo bands (`1000–1400`, `1400–1800`, `1800–2200`, `2200+`) and core tactical themes (`fork`, `pin`, `skewer`, `discoveredAttack`, `deflection`, `attraction`, `sacrifice`, `mateIn1`, `mateIn2`, `backRankMate`, `endgame`).
- **Deduplication (Anti-Leakage Requirement `DR-01`):**
  - Every puzzle's starting board state (after applying the setup move in Lichess puzzles) is hashed via **Zobrist hashing** (`chess.polyglot.zobrist_hash(board)`).
  - Duplicate Zobrist hashes are removed **prior** to splitting.
  - Zero Zobrist hash intersection is asserted by unit tests across `train`, `val`, and `test`.
- **Splits:**
  - `train`: `~20,000–35,000` puzzles (subset of `5,000–10,000` enriched with verified explanations for Stage 1 SFT; remainder available for Stage 2 RL/Preference tuning).
  - `val`: `500` stratified puzzles (hyperparameter & checkpoint selection).
  - `test`: `500` stratified puzzles (**locked**; never used for prompt tuning or early stopping).
- **Teacher Explanation Synthesis (`DR-02`):**
  - For Stage 1 SFT, explanations are generated by prompting a frontier model with the **ground-truth** FEN, Stockfish best move, PV line, and Lichess motifs so the teacher cannot hallucinate the move.
  - Generated records failing Pydantic validation or legality checks are automatically discarded.

---

## 4. Verifiable Oracle & Reward Specification

### 4.1 Deterministic Oracle Configuration
- **Rules Engine:** `python-chess` (exact legality, move application, Zobrist hashing).
- **Chess Engine:** `Stockfish` running with fixed deterministic limits for evaluation consistency:
  - Fixed depth `D = 12` (or fixed node budget, e.g., `50,000` nodes) and `Threads = 1` per worker during benchmark evaluation so CPL metrics are reproducible across machines.

### 4.2 Multi-Objective Reward Function (Stage 2 Alignment)
For any candidate model response $y$ given puzzle $(b, m^*, T^*)$ where $b$ is the board state, $m^*$ is the ground-truth Lichess optimal move, and $T^*$ is the ground-truth set of tactical motifs:

$$R_{\text{total}}(y) = 0.15 \, R_{\text{schema}}(y) + 0.25 \, R_{\text{legal}}(y) + 0.45 \, R_{\text{tactics}}(y) + 0.15 \, R_{\text{motifs}}(y)$$

Where each component is bounded in $[0, 1]$:

1. **Schema Validity ($R_{\text{schema}}$):**
   - $1.0$ if $y$ parses into the strict Pydantic schema with no extra garbage; $0.0$ otherwise.
2. **Sequential Legality ($R_{\text{legal}}$):**
   - $0.0$ if `best_move` is missing or illegal on $b$.
   - $0.7$ if `best_move` is legal.
   - $+0.3 \times \frac{\text{legal PV moves}}{\text{total PV moves}}$ for sequential legality of `principal_variation` starting with `best_move`.
3. **Tactical Quality ($R_{\text{tactics}}$):**
   - $0.0$ if `best_move` is illegal.
   - $1.0$ if `best_move == m^*` (exact puzzle solution).
   - Otherwise, compute Stockfish Centipawn Loss $\text{CPL} = \max(0, \text{eval}(m^*) - \text{eval}(\text{best\_move}))$ from side-to-move perspective (clamping mate scores to $\pm 1000$ cp):
     $$R_{\text{tactics}} = \begin{cases} \exp(-\text{CPL} / 100) & \text{if } \text{CPL} \le 150 \\ 0.0 & \text{if } \text{CPL} > 150 \text{ (blunder cutoff)} \end{cases}$$
4. **Motif Classification ($R_{\text{motifs}}$):**
   - Set-level F1 score between predicted `tactical_motifs` (filtered to the controlled vocabulary) and $T^*$.

> **Anti-Reward-Hacking Rule:** If $R_{\text{schema}} = 0$, all downstream rewards default to $0$. If `best_move` is illegal, $R_{\text{tactics}} = 0$.

---

## 5. Modeling & Post-Training Requirements

| Dimension | Specification |
| :--- | :--- |
| **Primary Base Model** | `Qwen/Qwen2.5-3B-Instruct` (fast iteration, fits GRPO/DPO on 24 GB VRAM, runs quantized locally on GTX 1650 Ti) |
| **Optional Stretch Comparison** | `Qwen/Qwen2.5-7B-Instruct` (only if M1–M3 finish under $40 AWS spend) |
| **Stage 1 — SFT** | `QLoRA` (4-bit NF4, `bf16` compute on A10G, LoRA rank `r=16` or `32`, target linear attention + MLP projections) via `Unsloth` / `TRL` |
| **Stage 2 — Alignment** | **Primary:** Online `GRPO` (`TRL GRPOTrainer`) using $R_{\text{total}}$ directly. **Fallback (if VRAM/time constrained):** Offline `DPO` generated by sampling $K=6$ completions per puzzle from Stage 1 SFT and pairing highest vs. lowest Stockfish-scored completions ($\Delta R \ge 0.25$). |
| **Export & Quantization** | Merge LoRA weights into base model; export to **AWQ/FP8** (for `vLLM` GPU benchmarks) and **GGUF `Q4_K_M`** (for local GTX 1650 Ti & low-cost CPU serving). |

---

## 6. Functional Requirements (Serving & Backend)

- **`FR-01` Inference Endpoint (`POST /v1/analyze`):** Accepts `{ "fen": "<string>", "bypass_cache": false }`, returns the validated tactical JSON plus metadata (`cache_hit`, `guardrail_triggered`, `latency_ms`, `model_version`, `zobrist_hash`).
- **`FR-02` FEN Validation & Normalization:** Rejects malformed or terminal FENs with HTTP `422 Unprocessable Entity` and descriptive error payload.
- **`FR-03` Zobrist Hash Cache (`Redis`):** Computes canonical 64-bit Zobrist hash of the board state and checks Redis before invoking the LLM; stores validated responses with configurable TTL (default `24h`).
- **`FR-04` Inference Client Abstraction:** Decouples the FastAPI gateway from the underlying OpenAI-compatible inference backend so it seamlessly switches between `llama.cpp` server (local/CPU) and `vLLM` (AWS GPU) via environment variables.
- **`FR-05` Deterministic Legality Guardrail:** Every uncached model output is verified with `python-chess`. If `best_move` is illegal or JSON fails schema validation, the gateway executes up to `1` constrained retry (passing legal moves or lower temperature); if still invalid, returns a structured error and increments `guardrail_failure_total`.
- **`FR-06` Observability (`GET /metrics`):** Exposes Prometheus metrics: request count by status, cache hit/miss ratio, end-to-end latency histogram (`p50/p95/p99`), inference backend latency, guardrail retry rate, and illegal-move rate.
- **`FR-07` Health & Readiness (`GET /health`, `GET /ready`):** Reports API liveness and upstream connectivity to Redis and the inference server.

---

## 7. Non-Functional Requirements & Target SLAs

### 7.1 ML Quality Targets (Measured on Locked 500-Puzzle Test Set)
> These are engineering targets guiding iteration; actual numbers will be recorded verbatim regardless of outcome.

| Metric | Target SLA (Stage 2 Model) | Hard CI Eval Gate Minimum |
| :--- | :---: | :---: |
| **JSON Schema Validity** | $\ge 99.0\%$ | $\ge 97.0\%$ |
| **Legal `best_move` Rate (pre-guardrail)** | $\ge 95.0\%$ | $\ge 90.0\%$ |
| **Avg Centipawn Loss (CPL)** | $\ge 40\%$ reduction vs. Base | Must strictly beat Base model |
| **Exact Puzzle Match** | $\ge 2\times$ Base model | Must strictly beat Base model |
| **Tactical Motif F1** | $\ge 0.55$ | Must strictly beat Base model |

### 7.2 Serving Performance & Reliability Targets (`k6` Load Tests)
- **`NFR-01` Cache Hit Latency:** `p95 < 15 ms` via Redis Zobrist lookup.
- **`NFR-02` Cache Miss Latency (GPU `vLLM` on `g5.xlarge`):** `p95 < 450 ms` under sustained concurrent load (`20–50 VUs` with mixed hit/miss traffic).
- **`NFR-03` Post-Guardrail Legality:** `100%` of HTTP `200` responses must contain a legal UCI `best_move`.
- **`NFR-04` Quantization Degradation Budget:** Quantized model (`AWQ`/`GGUF`) must retain $\ge 97\%$ of full-precision Stage 2 legal-move rate and within $+10$ cp of Stage 2 average CPL.
- **`NFR-05` Security & Input Safety:** Strict Pydantic payload limits, rate limiting on `/v1/analyze`, no arbitrary code execution, non-root Docker container, secrets injected strictly via environment variables / AWS IAM roles (never committed to Git).
- **`NFR-06` Reproducibility:** All benchmark reports embed `git_commit`, `dataset_hash`, `model_id`, `stockfish_version`, and `seed`.

---

## 8. CI/CD & Automated Eval Gate Specification

Implemented in `.github/workflows/ci.yml`:

1. **On Every Pull Request (`Fast CI` — runs on GitHub Ubuntu runner, <3 min):**
   - `ruff check` and `ruff format --check`
   - `pytest` unit test suite (FEN normalization, Zobrist hashing, anti-leakage assertions, reward math with Stockfish binary installed in CI, FastAPI route & mocked guardrail/cache tests)
   - Docker build validation (`docker build` for the API image)
2. **Model Promotion Gate (`Eval Gate` — manual dispatch or `reports/*.json` update):**
   - Validates that a candidate model's eval report meets all **Hard CI Eval Gate Minimums** from Section 7.1 and does not regress key metrics beyond tolerance (`-1%` legality, `+15` CPL) compared to the current champion in `reports/champion.json`.

---

## 9. Infrastructure, Hardware Topology & AWS Budget Governance

### 9.1 Compute Split
- **Local Workstation (Windows, GTX 1650 Ti 4–6 GB VRAM, CPU) — `$0`:**
  - Code development, linting, `pytest`, Stockfish eval development, dataset preprocessing, Docker Compose testing, local `llama.cpp` GGUF inference testing.
- **AWS Cloud (`$100` Credits Available, Region `us-east-2`):**
  - `Amazon S3`: Versioned storage for processed datasets, LoRA adapters, merged/quantized weights, and eval artifacts.
  - `Amazon SageMaker Training Jobs` (`ml.g5.xlarge`, `1× NVIDIA A10G 24 GB`, `bf16` support): Ephemeral managed GPU compute for Stage 1 SFT and Stage 2 GRPO/DPO, auto-terminating upon completion with `MaxRuntimeInSeconds` spend bounds.
  - `Amazon ECR`: Docker image registry for FastAPI gateway and inference containers.
  - `Amazon EC2` / `ECS` (CPU or GPU depending on approved quota): Production serving and `k6` load benchmarks.

### 9.2 AWS Budget Allocation (Hard Cap: `$40` of `$100` Credits)

| Resource | Estimated Usage | Est. Cost (USD) | Guardrail |
| :--- | :--- | :---: | :--- |
| `SageMaker ml.g5.xlarge` — Stage 1 SFT (25k × 2 ep) | ~2–3 hrs (`On-Demand` / `Spot`) | `$2 – $5` | Auto-terminates on completion + `MaxRuntimeInSeconds` hard cap |
| `SageMaker ml.g5.xlarge` — Stage 2 GRPO/DPO | ~4–6 hrs (`On-Demand` / `Spot`) | `$3 – $8` | Checkpoint every `N` steps to S3 |
| `EC2 g5.xlarge` — `vLLM` + `k6` Benchmarks | ~3 hrs | `$3` | Run scripted benchmark, save reports, stop instance |
| `S3` + `ECR` + EBS storage | ~50 GB over 2 months | `$2 – $5` | Lifecycle rules on temp checkpoints |
| **Buffer / Re-runs (e.g., 7B stretch)** | Contingent | `$10 – $20` | **AWS Budgets Alarms at `$25` and `$50`** |
| **Total Expected Spend** | | **`$20 – $40`** | **Leaves `$60+` credit untouched** |

---

## 10. Risks & Mitigations

| Risk | Impact | Mitigation |
| :--- | :--- | :--- |
| **AWS GPU Quota is `0` on new account** | Blocks M2 training start | Request `4 vCPUs` for `G and VT instances` during M0 while building M1 locally. |
| **FEN tokenization limits base/SFT accuracy** | High illegal move rate | Run controlled `EXP-01` ablation (`Raw FEN` vs `FEN + ASCII`) early in M1/M2. |
| **GRPO memory pressure / training instability** | OOM or reward collapse | Start with `Qwen2.5-3B` + `Unsloth` gradient checkpointing; retain offline Stockfish-scored **DPO** as clean fallback. |
| **Reward hacking (short/generic explanations)** | Model games format reward without real tactics | Weight `R_tactics` highest (`0.45`) and enforce length/schema constraints; audit 30 test samples qualitatively. |
| **Accidental AWS spend** | Depletes $100 credits | Billing alarms at `$25/$50`, local smoke tests before launch, shell auto-stop timer on EC2 runs. |

---

## 11. Milestones & Definition of Done (DoD)

| Milestone | Key Deliverables | Definition of Done |
| :--- | :--- | :--- |
| **M0 — Spec, Scaffolding & CI** | `README.md`, `docs/ML_SRS.md`, `docs/EXPERIMENT_LOG.md`, `pyproject.toml`, `src/schema.py`, `src/board.py`, `tests/`, `.github/workflows/ci.yml` | `ruff` and `pytest` pass locally and in GitHub Actions; AWS GPU quota requested. |
| **M1 — Data, Oracle & Baselines** | `src/data/build_dataset.py`, `src/eval/reward.py`, `src/eval/benchmark.py`, locked 500-puzzle `test` set uploaded to S3, Baseline runs (`Base Raw FEN`, `Base FEN+ASCII`, `Frontier`) | Zero Zobrist overlap verified by test; first 3 rows of benchmark matrix populated in `EXPERIMENT_LOG.md`. |
| **M2 — Stage 1: SFT (`QLoRA`)** | `configs/sft.yaml`, `src/train/sft.py`, local smoke test, AWS `g5.xlarge` run, board representation ablation | Stage 1 adapter saved in S3; measurable improvement over base logged on locked test set. |
| **M3 — Stage 2: Alignment & Quantization** | `src/train/align.py` (GRPO/DPO), merged + quantized `AWQ`/`GGUF` exports, full eval comparison | Stage 2 meets target SLAs vs. SFT/Base; quantization degradation within budget (`NFR-04`). |
| **M4 — Production Serving, AWS & Load Tests** | `src/serving/` (`FastAPI` + `Redis` Zobrist + guardrail + `/metrics`), `docker/`, `loadtest/k6_script.js`, Eval Gate workflow, final `README.md` with charts | `k6` load test executed on AWS; p50/p95/p99 and RPS documented; portfolio README and resume bullets finalized. |
