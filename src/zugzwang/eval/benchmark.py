"""Reproducible benchmark harness and CI Eval Gate verifier (ML-SRS §7-8)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol
from urllib import error as urllib_error
from urllib import request as urllib_request

import yaml
from pydantic import BaseModel, ConfigDict, Field

from zugzwang.board import BoardRepresentation, format_board_prompt
from zugzwang.data.build_dataset import PuzzleRecord
from zugzwang.eval.reward import MoveEvaluator, RewardBreakdown, RewardWeights, score_response
from zugzwang.schema import TACTICAL_MOTIFS

MOTIF_LIST_STR = ", ".join(sorted(TACTICAL_MOTIFS))

SYSTEM_PROMPT = (
    "You are Zugzwang, a tactical chess analysis engine. "
    "Given a chess position, return ONLY a valid JSON object matching this exact schema "
    "(no markdown fences, no extra keys):\n"
    "{\n"
    '  "best_move": "<legal UCI move, e.g. f3g5>",\n'
    '  "principal_variation": ["<best_move>", "<reply_uci>", "<continuation_uci>"],\n'
    '  "tactical_motifs": ["<1 to 4 motifs from allowed list>"],\n'
    '  "eval_bucket": '
    '"winning_white | advantage_white | equal | advantage_black | winning_black",\n'
    '  "explanation": "<concise 15-300 char tactical explanation>"\n'
    "}\n"
    f"Allowed tactical_motifs: {MOTIF_LIST_STR}."
)


class PredictionClient(Protocol):
    """Protocol for any inference client (vLLM, llama.cpp, Gemini, or test stub)."""

    def predict(self, system_prompt: str, user_prompt: str) -> tuple[str, float]:
        """Return (raw_output_text, latency_ms)."""
        ...


RETRYABLE_HTTP_STATUSES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


def load_dotenv_file(path: Path = Path(".env")) -> None:
    """Load KEY=VALUE pairs from a local .env file without overriding existing env vars."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


class OpenAICompatibleClient:
    """Zero-extra-dependency client for vLLM, llama.cpp, or OpenAI-compatible APIs."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
        timeout_s: float = 60.0,
        rpm: float | None = None,
        max_retries: int = 5,
        base_backoff_s: float = 5.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or self._resolve_api_key(self.base_url)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.rpm = rpm
        self.max_retries = max_retries
        self.base_backoff_s = base_backoff_s
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._last_request_ts: float | None = None

    @staticmethod
    def _resolve_api_key(base_url: str) -> str:
        if "generativelanguage.googleapis.com" in base_url:
            return os.getenv("GEMINI_API_KEY") or os.getenv("OPENAI_API_KEY") or "EMPTY"
        return os.getenv("OPENAI_API_KEY") or os.getenv("GEMINI_API_KEY") or "EMPTY"

    def _wait_for_rate_limit(self) -> None:
        if self.rpm is None or self.rpm <= 0:
            return
        min_interval = 60.0 / self.rpm
        now = self._clock()
        if self._last_request_ts is not None:
            elapsed = now - self._last_request_ts
            if elapsed < min_interval:
                self._sleep(min_interval - elapsed)
        self._last_request_ts = self._clock()

    def _retry_delay_s(self, exc: Exception, attempt: int) -> float:
        if isinstance(exc, urllib_error.HTTPError) and exc.headers is not None:
            retry_after = exc.headers.get("Retry-After")
            if retry_after is not None:
                try:
                    return max(0.0, float(retry_after))
                except ValueError:
                    pass
        return self.base_backoff_s * (2**attempt)

    def predict(self, system_prompt: str, user_prompt: str) -> tuple[str, float]:
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        body = json.dumps(payload).encode("utf-8")

        for attempt in range(self.max_retries + 1):
            self._wait_for_rate_limit()
            req = urllib_request.Request(
                f"{self.base_url}/chat/completions",
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
            start = time.perf_counter()
            try:
                with urllib_request.urlopen(req, timeout=self.timeout_s) as resp:
                    raw_json = json.loads(resp.read().decode("utf-8"))
                latency_ms = (time.perf_counter() - start) * 1000.0
                content = raw_json["choices"][0]["message"]["content"]
                return str(content), latency_ms
            except urllib_error.HTTPError as exc:
                if exc.code not in RETRYABLE_HTTP_STATUSES or attempt >= self.max_retries:
                    err_body = exc.read().decode("utf-8", errors="replace")[:500]
                    print(f"HTTP {exc.code} error body: {err_body}", file=sys.stderr, flush=True)
                    raise
                delay = self._retry_delay_s(exc, attempt)
                print(
                    f"[retry {attempt + 1}/{self.max_retries}] HTTP {exc.code}; "
                    f"sleeping {delay:.1f}s...",
                    file=sys.stderr,
                    flush=True,
                )
                self._sleep(delay)
            except (urllib_error.URLError, TimeoutError) as exc:
                if attempt >= self.max_retries:
                    raise
                delay = self._retry_delay_s(exc, attempt)
                print(
                    f"[retry {attempt + 1}/{self.max_retries}] Network error ({exc}); "
                    f"sleeping {delay:.1f}s...",
                    file=sys.stderr,
                    flush=True,
                )
                self._sleep(delay)

        raise RuntimeError("Unreachable retry loop termination.")


class EloBandMetrics(BaseModel):
    """Per-Elo-band metric slice."""

    model_config = ConfigDict(extra="forbid")

    count: int
    json_valid_rate: float
    legal_move_rate: float
    exact_match_rate: float
    avg_cpl: float | None
    motif_f1: float
    avg_total_reward: float


class BenchmarkSummary(BaseModel):
    """Aggregated evaluation metrics for a single benchmark run."""

    model_config = ConfigDict(extra="forbid")

    total_puzzles: int = Field(..., ge=1)
    json_valid_rate: float = Field(..., ge=0.0, le=1.0)
    legal_move_rate: float = Field(..., ge=0.0, le=1.0)
    exact_match_rate: float = Field(..., ge=0.0, le=1.0)
    avg_cpl: float | None = Field(default=None, ge=0.0)
    motif_f1: float = Field(..., ge=0.0, le=1.0)
    avg_total_reward: float = Field(..., ge=0.0, le=1.0)
    p50_latency_ms: float = Field(..., ge=0.0)
    p95_latency_ms: float = Field(..., ge=0.0)
    by_elo_band: dict[str, EloBandMetrics]


class BenchmarkReport(BaseModel):
    """Reproducible benchmark artifact embedding provenance metadata (NFR-06)."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    timestamp_utc: str
    git_commit: str
    dataset_path: str
    dataset_sha256: str
    model_id: str
    representation: BoardRepresentation
    stockfish_version: str
    seed: int
    summary: BenchmarkSummary


class EvalGateConfig(BaseModel):
    """Thresholds enforced by the automated CI Eval Gate (ML-SRS §7.1 & §8)."""

    model_config = ConfigDict(extra="forbid")

    min_json_valid_rate: float = 0.97
    min_legal_move_rate: float = 0.90
    max_legality_regression: float = 0.01
    max_cpl_regression: float = 15.0


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * q
    low = int(idx)
    high = min(low + 1, len(ordered) - 1)
    frac = idx - low
    return ordered[low] * (1.0 - frac) + ordered[high] * frac


def _slice_metrics(items: Sequence[RewardBreakdown]) -> EloBandMetrics:
    n = len(items)
    cpls = [b.cpl for b in items if b.cpl is not None]
    return EloBandMetrics(
        count=n,
        json_valid_rate=sum(1 for b in items if b.r_schema >= 1.0) / n,
        legal_move_rate=sum(1 for b in items if b.best_move_legal) / n,
        exact_match_rate=sum(1 for b in items if b.exact_match) / n,
        avg_cpl=(sum(cpls) / len(cpls)) if cpls else None,
        motif_f1=sum(b.r_motifs for b in items) / n,
        avg_total_reward=sum(b.r_total for b in items) / n,
    )


def aggregate_metrics(
    breakdowns: Sequence[RewardBreakdown],
    latencies_ms: Sequence[float],
) -> BenchmarkSummary:
    """Aggregate per-puzzle reward breakdowns and latencies into a BenchmarkSummary."""
    if not breakdowns:
        raise ValueError("Cannot aggregate metrics over an empty sequence of breakdowns.")

    overall = _slice_metrics(breakdowns)
    grouped: dict[str, list[RewardBreakdown]] = defaultdict(list)
    for item in breakdowns:
        grouped[item.elo_band].append(item)

    by_band = {band: _slice_metrics(items) for band, items in sorted(grouped.items())}
    return BenchmarkSummary(
        total_puzzles=overall.count,
        json_valid_rate=overall.json_valid_rate,
        legal_move_rate=overall.legal_move_rate,
        exact_match_rate=overall.exact_match_rate,
        avg_cpl=overall.avg_cpl,
        motif_f1=overall.motif_f1,
        avg_total_reward=overall.avg_total_reward,
        p50_latency_ms=_percentile(latencies_ms, 0.50),
        p95_latency_ms=_percentile(latencies_ms, 0.95),
        by_elo_band=by_band,
    )


def check_eval_gate(
    candidate: BenchmarkSummary,
    champion: BenchmarkSummary | None,
    config: EvalGateConfig | None = None,
) -> tuple[bool, list[str]]:
    """Evaluate hard minimums and anti-regression gates against the current champion."""
    gate = config or EvalGateConfig()
    failures: list[str] = []

    if candidate.json_valid_rate < gate.min_json_valid_rate:
        failures.append(
            f"JSON valid rate {candidate.json_valid_rate:.4f} < "
            f"minimum {gate.min_json_valid_rate:.4f}"
        )

    if candidate.legal_move_rate < gate.min_legal_move_rate:
        failures.append(
            f"Legal move rate {candidate.legal_move_rate:.4f} < "
            f"minimum {gate.min_legal_move_rate:.4f}"
        )

    if champion is not None:
        legality_drop = champion.legal_move_rate - candidate.legal_move_rate
        if legality_drop > gate.max_legality_regression:
            failures.append(
                f"Legality regressed by {legality_drop:.4f} "
                f"(allowed <= {gate.max_legality_regression:.4f})"
            )

        if candidate.avg_cpl is not None and champion.avg_cpl is not None:
            cpl_increase = candidate.avg_cpl - champion.avg_cpl
            if cpl_increase > gate.max_cpl_regression:
                failures.append(
                    f"Avg CPL regressed by +{cpl_increase:.2f} cp "
                    f"(allowed <= +{gate.max_cpl_regression:.2f} cp)"
                )

    return (len(failures) == 0, failures)


def load_puzzles_jsonl(path: Path) -> list[PuzzleRecord]:
    """Load PuzzleRecord objects from a JSONL split file."""
    records: list[PuzzleRecord] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(PuzzleRecord.model_validate_json(stripped))
    return records


def _git_commit_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_prediction_cache(path: Path | None) -> dict[str, tuple[str, float]]:
    cached: dict[str, tuple[str, float]] = {}
    if path is None or not path.is_file():
        return cached
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            cached[str(row["puzzle_id"])] = (str(row["raw_output"]), float(row["latency_ms"]))
    return cached


def _append_prediction_cache(
    path: Path | None,
    puzzle_id: str,
    raw_output: str,
    latency_ms: float,
) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "puzzle_id": puzzle_id,
        "raw_output": raw_output,
        "latency_ms": latency_ms,
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
        fh.flush()


def run_benchmark(
    *,
    puzzles: Sequence[PuzzleRecord],
    client: PredictionClient,
    evaluator: MoveEvaluator | None,
    run_id: str,
    model_id: str,
    representation: BoardRepresentation,
    dataset_path: str,
    dataset_sha256: str,
    stockfish_version: str = "mock",
    seed: int = 42,
    weights: RewardWeights | None = None,
    blunder_cpl_cutoff: float = 150.0,
    cpl_decay_scale: float = 100.0,
    predictions_cache_path: Path | None = None,
    progress_every: int = 25,
) -> BenchmarkReport:
    """Run deterministic evaluation over all puzzles with optional resumable caching."""
    cached = _load_prediction_cache(predictions_cache_path)
    breakdowns: list[RewardBreakdown] = []
    latencies: list[float] = []
    total = len(puzzles)

    for idx, puzzle in enumerate(puzzles, start=1):
        if puzzle.puzzle_id in cached:
            raw_output, latency_ms = cached[puzzle.puzzle_id]
        else:
            user_prompt = format_board_prompt(puzzle.puzzle_fen, representation=representation)
            raw_output, latency_ms = client.predict(SYSTEM_PROMPT, user_prompt)
            _append_prediction_cache(
                predictions_cache_path, puzzle.puzzle_id, raw_output, latency_ms
            )

        latencies.append(latency_ms)
        breakdowns.append(
            score_response(
                raw_output,
                puzzle,
                evaluator=evaluator,
                weights=weights,
                blunder_cpl_cutoff=blunder_cpl_cutoff,
                cpl_decay_scale=cpl_decay_scale,
            )
        )

        if progress_every > 0 and (idx % progress_every == 0 or idx == total):
            legal_so_far = sum(1 for b in breakdowns if b.best_move_legal) / idx
            valid_so_far = sum(1 for b in breakdowns if b.r_schema >= 1.0) / idx
            print(
                f"[{run_id}] {idx}/{total} | json={valid_so_far:.1%} | legal={legal_so_far:.1%}",
                flush=True,
            )

    summary = aggregate_metrics(breakdowns, latencies)
    return BenchmarkReport(
        run_id=run_id,
        timestamp_utc=datetime.now(UTC).isoformat(),
        git_commit=_git_commit_sha(),
        dataset_path=dataset_path,
        dataset_sha256=dataset_sha256,
        model_id=model_id,
        representation=representation,
        stockfish_version=stockfish_version,
        seed=seed,
        summary=summary,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Zugzwang benchmark or CI Eval Gate.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_cmd = subparsers.add_parser("run", help="Evaluate an OpenAI-compatible model endpoint.")
    run_cmd.add_argument("--run-id", required=True)
    run_cmd.add_argument("--dataset", type=Path, required=True)
    run_cmd.add_argument("--base-url", required=True)
    run_cmd.add_argument("--model", required=True)
    run_cmd.add_argument(
        "--representation",
        choices=["raw_fen", "fen_plus_ascii"],
        default="fen_plus_ascii",
    )
    run_cmd.add_argument("--config", type=Path, default=Path("configs/eval.yaml"))
    run_cmd.add_argument("--output", type=Path, required=True)
    run_cmd.add_argument("--limit", type=int, default=None)
    run_cmd.add_argument(
        "--rpm",
        type=float,
        default=None,
        help="Optional max requests per minute to respect API rate limits (e.g. 10).",
    )
    run_cmd.add_argument(
        "--max-retries",
        type=int,
        default=5,
        help="Max retries with exponential backoff on HTTP 429/5xx errors.",
    )
    run_cmd.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Max completion tokens per puzzle.",
    )
    run_cmd.add_argument(
        "--predictions-cache",
        type=Path,
        default=None,
        help="Optional JSONL path to cache raw predictions per puzzle_id for safe resume.",
    )

    gate_cmd = subparsers.add_parser("gate", help="Verify candidate report against Eval Gate.")
    gate_cmd.add_argument("--candidate", type=Path, required=True)
    gate_cmd.add_argument("--champion", type=Path, default=None)
    gate_cmd.add_argument("--config", type=Path, default=Path("configs/eval.yaml"))

    load_dotenv_file()
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    if args.command == "gate":
        candidate_report = BenchmarkReport.model_validate_json(
            args.candidate.read_text(encoding="utf-8")
        )
        champion_summary = None
        if args.champion is not None and args.champion.exists():
            champion_report = BenchmarkReport.model_validate_json(
                args.champion.read_text(encoding="utf-8")
            )
            champion_summary = champion_report.summary

        gate_cfg = EvalGateConfig.model_validate(cfg["eval_gate"])
        passed, failures = check_eval_gate(candidate_report.summary, champion_summary, gate_cfg)
        if not passed:
            print("EVAL GATE FAILED:")
            for reason in failures:
                print(f"  - {reason}")
            raise SystemExit(1)
        print("EVAL GATE PASSED.")
        return

    from zugzwang.eval.reward import StockfishOracle

    puzzles = load_puzzles_jsonl(args.dataset)
    if args.limit is not None:
        puzzles = puzzles[: args.limit]

    oracle_cfg = cfg["oracle"]
    reward_cfg = cfg["reward"]
    weights = RewardWeights.model_validate(reward_cfg["weights"])
    client = OpenAICompatibleClient(
        base_url=args.base_url,
        model=args.model,
        max_tokens=args.max_tokens,
        rpm=args.rpm,
        max_retries=args.max_retries,
    )

    with StockfishOracle(
        stockfish_path=oracle_cfg["stockfish_path"],
        depth=oracle_cfg["depth"],
        nodes=oracle_cfg["nodes"],
        threads=oracle_cfg["threads"],
        hash_mb=oracle_cfg["hash_mb"],
        mate_score_cp=oracle_cfg["mate_score_cp"],
    ) as oracle:
        report = run_benchmark(
            puzzles=puzzles,
            client=client,
            evaluator=oracle,
            run_id=args.run_id,
            model_id=args.model,
            representation=args.representation,
            dataset_path=str(args.dataset),
            dataset_sha256=_file_sha256(args.dataset),
            stockfish_version=oracle.engine_name,
            seed=int(cfg["seed"]),
            weights=weights,
            blunder_cpl_cutoff=float(reward_cfg["blunder_cpl_cutoff"]),
            cpl_decay_scale=float(reward_cfg["cpl_decay_scale"]),
            predictions_cache_path=args.predictions_cache,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    print(f"Saved report to {args.output}")


if __name__ == "__main__":
    main()
