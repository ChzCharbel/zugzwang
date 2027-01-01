# Experiment Log

> Living engineering registry for **Zugzwang**. Every ablation, training run, quantization export, and serving load test is logged here with reproducible metadata before updating `README.md`.

---

## Run Registry (ML Benchmarks — Locked 500-Puzzle Test Set)

| Run ID | Date | Git Commit | Stage / Experiment | Model | Representation | JSON Valid (%) | Legal Move (%) | Exact Match (%) | Avg CPL (↓) | Motif F1 (↑) | Decision |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `EXP-00` | 2026-12-29 | `d69c24e` | Base Zero-Shot | `Qwen2.5-3B-Instruct` (`Q4_K_M`) | `raw_fen` | 57.0% | 1.2% | 0.0% | 1301.8 | 0.039 | Baseline (`p95: 1168 ms`) |
| `EXP-01` | 2026-12-29 | `d69c24e` | Board Repr Ablation | `Qwen2.5-3B-Instruct` (`Q4_K_M`) | `fen_plus_ascii` | 62.6% | 1.4% | 0.0% | 1307.3 | 0.050 | +5.6pp JSON, +28% rel Motif F1; still fails legality zero-shot (`p95: 1518 ms`) |
| `EXP-02` | 2026-12-30 | `0ea6c47` | Frontier Reference | `gemini-3.5-flash-lite` | `fen_plus_ascii` | 81.0% | 71.2% | 31.8% | 510.0 | 0.266 | Frontier ceiling (`p50: 1077 ms`, `p95: 5380 ms`) |
| `EXP-03` | 2027-01-01 | `a0308a2` | Stage 1 SFT (`QLoRA`, 1 ep) | `Qwen2.5-3B-Instruct` (`Q4_K_M`) | `fen_plus_ascii` | 100.0% | 68.2% | 11.8% | 1039.5 | 0.470 | Beats Gemini on JSON (+19pp) & Motif F1 (+77% rel); fails 90% legal gate -> motivates M3 RL/DPO |
| `EXP-04` | 2027-01-01 | `daa2189` | Stage 2A On-Policy DPO (2 ep, `β=0.1`) | `EXP-03` merged (`Q4_K_M`) | `fen_plus_ascii` | 94.4% | 56.6% | 9.6% | 996.0 | 0.304 | **REJECTED by Eval Gate** (likelihood displacement + motif-length hacking); `EXP-03` remains champion -> motivates `EXP-05` Online GRPO |
| `EXP-05` | TBD | — | Stage 2B Online Stockfish `GRPO` | `EXP-03` merged | `fen_plus_ascii` | — | — | — | — | — | Champion candidate |
| `EXP-06` | TBD | — | Quantization Check | Best Stage 2 (`AWQ`/`GGUF`) | `fen_plus_ascii` | — | — | — | — | — | Check `NFR-04` |

---

## Serving & Load-Test Registry (`k6`)

| Bench ID | Date | Environment | Inference Backend | Quantization | Traffic Mix (Hit/Miss) | VUs | RPS | p50 (ms) | p95 (ms) | p99 (ms) | Guardrail Retries (%) | Notes |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `SRV-01` | TBD | Local (GTX 1650 Ti) | `llama.cpp` | `GGUF Q4_K_M` | 50% / 50% | — | — | — | — | — | — | Local dev smoke |
| `SRV-02` | TBD | AWS `g5.xlarge` | `vLLM` | `AWQ` / `FP8` | 50% / 50% | — | — | — | — | — | — | Production benchmark |
| `SRV-03` | TBD | AWS `g5.xlarge` | `vLLM` | `AWQ` / `FP8` | 0% / 100% (cold) | — | — | — | — | — | — | Worst-case stress test |

---

## Detailed Experiment Notes

### [EXP-00 & EXP-01] Base Qwen2.5-3B-Instruct Zero-Shot Ablation (`raw_fen` vs `fen_plus_ascii`)
- **Date:** 2026-12-29
- **Commit / Config:** `d69c24e` / `configs/eval.yaml` (Stockfish 19, `depth=12`, `nodes=50000`, `threads=1`)
- **Dataset:** `data/processed/test.jsonl` (500 puzzles, SHA-256 `64af9337...b1edb`, 125 per Elo band)
- **Hardware & Cost:** Local `NVIDIA GeForce GTX 1660 Ti (6 GB)` via `llama.cpp` CUDA 12.4 (`$0.00` AWS spend, ~20.5 min total for 1,000 inferences)
- **Hypothesis:** Adding an explicit 8×8 labeled ASCII board (`fen_plus_ascii`) improves spatial grounding over raw FEN alone.
- **Results:**
  - Reports: `reports/exp00_qwen3b_base_raw_fen.json` & `reports/exp01_qwen3b_base_fen_plus_ascii.json`
  - `fen_plus_ascii` improved strict JSON validity (`57.0% -> 62.6%`, `+5.6 pp`), Motif F1 (`0.039 -> 0.050`, `+28%` rel.), and overall reward (`0.094 -> 0.104`) at a `+350 ms` p95 latency cost (~120 extra input tokens).
  - **Key finding:** Zero-shot prompting hits a hard wall on move legality (`1.2%`–`1.4%` legal, `0.0%` exact match), providing direct empirical justification for Stage 1 SFT (`QLoRA`) and Stage 2 Stockfish-verified alignment (`GRPO`/`DPO`).
- **Decision:** Keep `fen_plus_ascii` as primary representation for M2 SFT (and re-verify ablation post-SFT in `EXP-03`).

### [EXP-02] Frontier Reference Baseline (`gemini-3.5-flash-lite`, `fen_plus_ascii`)
- **Date:** 2026-12-30
- **Commit / Config:** `0ea6c47` / `configs/eval.yaml` (Stockfish 19, `depth=12`, `nodes=50000`, `threads=1`)
- **Dataset:** `data/processed/test.jsonl` (500 puzzles, SHA-256 `64af9337...b1edb`, 125 per Elo band)
- **Hardware & Cost:** Gemini API Free Tier (`12 RPM`, resumable JSONL cache across 2 sessions; `$0.00` spend)
- **Results:**
  - Report: `reports/exp02_gemini_3_5_flash_lite_fen_plus_ascii.json`
  - Overall: `81.0%` JSON valid, `71.2%` legal moves, `31.8%` exact puzzle match, `510.0 cp` avg CPL, `0.266` Motif F1, `0.474` avg total reward (`p50: 1,077 ms`, `p95: 5,380 ms`).
  - **Difficulty calibration confirmed across Elo bands (Exact Match):** `1000-1400: 41.6%` → `1400-1800: 38.4%` → `1800-2200: 24.8%` → `2200+: 22.4%`.
  - **Key finding:** Even a frontier cloud model drops `19%` on strict JSON schema and `28.8%` on move legality zero-shot with `5.4 s` p95 tail latency—setting a clear target for our Stage 1 + Stage 2 fine-tuned 3B model to beat on schema, legality, motif F1, and tail latency.
- **Decision:** M1 baselines complete. Proceed to **M2 (Stage 1 QLoRA SFT on Amazon SageMaker `ml.g5.xlarge`)**.

### [EXP-03] Stage 1 QLoRA SFT (`Qwen2.5-3B-Instruct`, 25k × 1 epoch, SageMaker `ml.g5.xlarge`)
- **Date:** 2027-01-01
- **Commit / Config:** `a0308a2` / `configs/sft.yaml` (`r=32`, `alpha=64`, NF4 + `bf16`, completion-only loss, 800 steps)
- **Training Job & Compute:** `zugzwang-sft-exp03-1ep-20261231-075254` on Amazon SageMaker `1× ml.g5.xlarge` Managed Spot (`us-east-2`), `TrainingTimeInSeconds: 12708`, `BillableTimeInSeconds: 4832` (~62% Spot savings). Final losses: `train_loss = 0.2586`, `eval_loss = 0.1747`. Exported merged weights quantized to `GGUF Q4_K_M` (`1.83 GiB`, `4.99 BPW`).
- **Hypothesis:** Grounded Stage 1 QLoRA SFT on 25,000 Stockfish-verified examples will eliminate schema failures and dramatically lift move legality and motif accuracy over base `EXP-01`.
- **Results (500 locked puzzles, Stockfish 19, local GTX 1660 Ti):**
  - Report: `reports/exp03_qwen3b_sft_fen_plus_ascii.json`
  - **JSON Valid:** `62.6% -> 100.0%` (`+37.4 pp` vs Base; beats `gemini-3.5-flash-lite` `81.0%` by `+19.0 pp`).
  - **Legal Move Rate:** `1.4% -> 68.2%` (`48.7×` vs Base; beats Gemini on `1000-1400` Elo `72.0%` vs `71.2%`).
  - **Exact Puzzle Match:** `0.0% -> 11.8%` (`59/500`).
  - **Tactical Motif F1:** `0.050 -> 0.470` (`9.4×` vs Base; beats Gemini `0.266` across all 4 Elo bands, reaching `0.521` on `2200+`).
  - **Avg Total Reward:** `0.104 -> 0.428` (`4.1×` vs Base; `90.3%` of Gemini's `0.474` at `3.4×` lower p95 latency: `1,565 ms` vs `5,380 ms`).
  - **CI Eval Gate:** `FAILED` strictly on `legal_move_rate (0.6820 < 0.9000)`.
- **Qualitative Error Analysis (all 159 illegal moves + sample legal blunders):**
  - Spatial grounding breakthrough: `empty_from_square = 0`, `opponent_piece = 1`, `illegal_geometry_or_check = 158` (`499/500` outputs selected an actual piece owned by the active player!).
  - Remaining failure modes are purely blocked sliding rays / pins / king-in-check legality (`31.8%`) and tactical blunders (`avg_cpl = 1039.5 cp`) because SFT token cross-entropy never explicitly penalizes illegal moves or high CPL.
- **Decision:** M2 complete. Directly motivates **M3 (Stage 2 Verifiable Alignment — `GRPO`/`DPO` with Stockfish reward)** targeting blocked-ray legality (`>=90%`) and CPL reduction.

### [EXP-04] Stage 2A On-Policy Stockfish DPO (`EXP-03` merged, 1,986 pairs × 2 epochs, SageMaker `ml.g5.xlarge`)
- **Date:** 2027-01-01
- **Commit / Config:** `daa2189` / `configs/dpo.yaml` (`r=16`, `alpha=32`, `β=0.1`, `lr=1e-5`, NF4 + `bf16`, `250` steps = 2 epochs, no NLL anchor)
- **Preference Dataset:** Locally mined on-policy from `EXP-03` (`K=3`, `temp=0.85`, `$0` AWS): `1,986` train pairs (`99.3%` yield, avg `ΔR = 0.7301`: `1,360` `illegal_move` [68.5%] + `621` `high_cpl_blunder` [31.3%] + `1` `invalid_json` + `4` `suboptimal`) and `200` val pairs (`100%` yield, avg `ΔR = 0.7360`), uploaded to `s3://zugzwang-ml-936247666656-us-east-2/datasets/v2-dpo/`.
- **Training Job & Compute:** `zugzwang-dpo-exp04-20270101-023246` on Amazon SageMaker `1× ml.g5.xlarge` Managed Spot (`us-east-2`), `TrainingTimeInSeconds: 5406`, `BillableTimeInSeconds: 1817` (~66.4% Spot savings). Offline validation metrics looked strong (`train_loss = 0.1958`, `eval_loss = 0.1568`, step-100 `eval_rewards/accuracies = 94.0%`, `eval_rewards/margins = +4.375`), but implicit chosen rewards drifted negative (`eval_rewards/chosen = -6.21`, step-220 train `rewards/chosen = -7.27`, `rewards/rejected = -13.30`). Exported merged weights quantized to `GGUF Q4_K_M` (`1.83 GiB`, `4.99 BPW`).
- **Hypothesis:** On-policy preference optimization contrasting Stockfish-verified solutions against `EXP-03`'s own illegal moves and blunders will raise `legal_move_rate` toward `>=90%` and lower `avg_cpl`.
- **Results (500 locked puzzles, Stockfish 19, local GTX 1660 Ti):**
  - Report: `reports/exp04_qwen3b_dpo_fen_plus_ascii.json`
  - **JSON Valid:** `100.0% -> 94.4%` (`-5.6 pp` regression vs `EXP-03`).
  - **Legal Move Rate:** `68.2% -> 56.6%` (`-11.6 pp` regression vs `EXP-03`).
  - **Exact Puzzle Match:** `11.8% -> 9.6%` (`48/500`).
  - **Avg CPL (legal moves):** `1039.5 -> 996.0` (**`-43.6 cp` improvement**, reaching `780.9 cp` on `2200+` puzzles).
  - **Tactical Motif F1:** `0.470 -> 0.304` (`-0.166` regression).
  - **Avg Total Reward:** `0.428 -> 0.358`.
  - **Latency:** `p50/p95 = 1,628 / 1,750 ms` (`+233 ms` p50 bloat vs `EXP-03`).
  - **CI Eval Gate (vs `EXP-03`):** **`FAILED` / REJECTED** on 3 checks: `JSON valid rate 0.9440 < 0.9700`, `Legal move rate 0.5660 < 0.9000`, and `Legality regressed by 0.1160 (allowed <= 0.0100)`.
- **Qualitative Error Analysis (all 28 invalid JSONs + all 189 illegal moves on valid JSON):**
  - **Root Cause 1 — DPO Likelihood Displacement:** Because `chosen` and `rejected` share ~90% identical structured JSON tokens and differ mainly in `best_move` (4–5 chars), vanilla DPO without an SFT/NLL anchor pulled down log-probabilities of both `rejected` and `chosen` (`rewards/chosen = -7.27`), eroding free-generation move legality despite `94%` offline pairwise accuracy. Piece-ownership grounding stayed intact (`illegal_geometry_or_check = 188`, `empty_from_square = 1`, `opponent_piece = 0`).
  - **Root Cause 2 — Motif-List Length / Repetition Hacking:** Of the 28 schema failures, ~19 violated `tactical_motifs` `max_length=4` by emitting `5`–`13` repeated motifs (e.g., `["crushing","endgame","zugzwang","xRayAttack","zugzwang"]`), 3 hit `EOF` truncation at `1,256`–`1,909` chars due to repetition loops (`max_tokens=512`), and 3 emitted a stray `}` after `principal_variation`. This length bias directly explains both the Motif F1 drop (`0.470 -> 0.304`) and the `+233 ms` latency increase.
- **Decision:** **REJECT `EXP-04`; keep `EXP-03` as production champion.** Empirically validates the necessity of deterministic Eval Gates over offline `eval_loss` and directly motivates **`EXP-05` (Stage 2B Online Stockfish GRPO)** starting from `EXP-03`, where live verifiable rewards ($R_{\text{schema}} = 0 \Rightarrow R_{\text{total}} = 0$) and an explicit KL penalty to `EXP-03` eliminate both likelihood displacement and length hacking.

### Template (Copy for each new run)
```markdown
### [EXP-XX] Title
- **Date:** YYYY-MM-DD
- **Commit / Config:** `<sha>` / `configs/<file>.yaml`
- **Hardware & Cost:** e.g., `AWS g5.xlarge Spot — 2.1 hrs (~$0.85)`
- **Hypothesis:** What we expect to improve and why.
- **Results:** Link to `reports/<run_id>.json` + key deltas vs. previous champion.
- **Qualitative Error Analysis (10 samples):** Main failure modes observed.
- **Decision:** Promote / Reject / Iterate.
```
