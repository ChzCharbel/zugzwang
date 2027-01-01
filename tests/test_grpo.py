"""Unit and integration tests for Stage 2B Online Stockfish-Verified GRPO."""

from __future__ import annotations

import json
import sys
import tarfile
from pathlib import Path

import chess
import pytest

from zugzwang.board import compute_zobrist_hash
from zugzwang.data.build_dataset import PuzzleRecord
from zugzwang.eval.reward import RewardWeights, StockfishOracle, resolve_stockfish_path
from zugzwang.train.grpo import (
    CachedMoveEvaluator,
    VerifiableChessRewardSuite,
    extract_completion_text,
    load_grpo_config,
    load_grpo_prompts,
    resolve_grpo_paths,
)

ITALIAN_FEN = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"
MATE_IN_ONE_FEN = "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1"


class CountingEvaluator:
    """Stub MoveEvaluator that records how many times compute_cpl is invoked."""

    def __init__(self, cpl_by_move: dict[str, float]) -> None:
        self.cpl_by_move = cpl_by_move
        self.calls = 0

    def compute_cpl(
        self,
        board: chess.Board,
        optimal_move_uci: str,
        candidate_move_uci: str,
    ) -> float:
        self.calls += 1
        return self.cpl_by_move.get(candidate_move_uci, 300.0)


def _sample_puzzle() -> PuzzleRecord:
    return PuzzleRecord(
        puzzle_id="p_grpo",
        puzzle_fen=ITALIAN_FEN,
        setup_move="g8f6",
        best_move="f3g5",
        principal_variation=["f3g5", "e8g8", "c4f7"],
        rating=1650,
        elo_band="1400-1800",
        tactical_motifs=["kingsideAttack", "fork"],
        zobrist_hash=compute_zobrist_hash(ITALIAN_FEN),
    )


def _make_json(
    best_move: str = "f3g5",
    pv: list[str] | None = None,
    motifs: list[str] | None = None,
) -> str:
    return json.dumps(
        {
            "best_move": best_move,
            "principal_variation": pv if pv is not None else [best_move, "e8g8", "c4f7"],
            "tactical_motifs": motifs if motifs is not None else ["kingsideAttack", "fork"],
            "eval_bucket": "winning_white",
            "explanation": "Ng5 attacks f7 immediately while opening lines toward the king.",
        }
    )


def test_extract_completion_text_handles_string_and_conversational_formats() -> None:
    assert extract_completion_text('{"a": 1}') == '{"a": 1}'
    assert extract_completion_text({"role": "assistant", "content": "hello"}) == "hello"
    assert (
        extract_completion_text(
            [
                {"role": "assistant", "content": "first"},
                {"role": "assistant", "content": "final"},
            ]
        )
        == "final"
    )
    assert extract_completion_text([]) == ""


def test_grpo_config_and_sagemaker_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = load_grpo_config(Path("configs/grpo.yaml"))
    assert cfg["training"]["beta"] == 0.04
    assert cfg["training"]["num_generations"] == 4
    assert cfg["training"]["per_device_train_batch_size"] % cfg["training"]["num_generations"] == 0
    assert cfg["model"]["max_completion_length"] == 220

    base_dir = tmp_path / "base"
    (base_dir / "merged").mkdir(parents=True)
    (base_dir / "merged" / "config.json").write_text("{}", encoding="utf-8")

    monkeypatch.setenv("SM_CHANNEL_TRAIN", str(tmp_path / "train"))
    monkeypatch.setenv("SM_CHANNEL_VAL", str(tmp_path / "val"))
    monkeypatch.setenv("SM_CHANNEL_BASE_MODEL", str(base_dir))
    monkeypatch.setenv("SM_MODEL_DIR", str(tmp_path / "out"))

    paths = resolve_grpo_paths(cfg)
    assert paths.train_file == tmp_path / "train" / "train.jsonl"
    assert paths.val_file == tmp_path / "val" / "val.jsonl"
    assert paths.base_model == str(base_dir / "merged")
    assert paths.output_dir == tmp_path / "out"


def test_load_grpo_prompts_builds_conversational_rows_with_metadata(tmp_path: Path) -> None:
    p1 = _sample_puzzle()
    jsonl = tmp_path / "train.jsonl"
    jsonl.write_text(p1.model_dump_json() + "\n", encoding="utf-8")

    rows = load_grpo_prompts(jsonl, representation="fen_plus_ascii", seed=42)
    assert len(rows) == 1
    row = rows[0]
    assert row["puzzle_id"] == "p_grpo"
    assert row["best_move"] == "f3g5"
    assert len(row["prompt"]) == 2
    assert row["prompt"][0]["role"] == "system"
    assert row["prompt"][1]["role"] == "user"
    assert "Board:\n8 |" in row["prompt"][1]["content"]


def test_reward_suite_enforces_gates_and_memoizes_across_components() -> None:
    puzzle = _sample_puzzle()
    counter = CountingEvaluator({"c4b5": 50.0})
    suite = VerifiableChessRewardSuite(
        evaluator=counter,
        weights=RewardWeights(),
    )

    exact_json = _make_json("f3g5", ["f3g5", "e8g8", "c4f7"])
    good_legal = _make_json("c4b5", ["c4b5"])
    illegal_move = _make_json("f3h8", ["f3h8"])
    # Regression check against EXP-04 motif-length hacking (>4 motifs fails schema -> 0.0!)
    motif_hack = _make_json(
        "f3g5",
        ["f3g5"],
        ["fork", "pin", "skewer", "advantage", "zugzwang"],
    )

    completions = [
        [{"role": "assistant", "content": exact_json}],
        [{"role": "assistant", "content": good_legal}],
        [{"role": "assistant", "content": illegal_move}],
        [{"role": "assistant", "content": motif_hack}],
    ]
    kwargs = {
        "puzzle_id": [puzzle.puzzle_id] * 4,
        "puzzle_fen": [puzzle.puzzle_fen] * 4,
        "setup_move": [puzzle.setup_move] * 4,
        "best_move": [puzzle.best_move] * 4,
        "principal_variation": [puzzle.principal_variation] * 4,
        "rating": [puzzle.rating] * 4,
        "elo_band": [puzzle.elo_band] * 4,
        "tactical_motifs": [puzzle.tactical_motifs] * 4,
        "zobrist_hash": [puzzle.zobrist_hash] * 4,
    }

    r_schema = suite.reward_schema(completions, **kwargs)
    r_legal = suite.reward_legal(completions, **kwargs)
    r_tactics = suite.reward_tactics(completions, **kwargs)
    r_motifs = suite.reward_motifs(completions, **kwargs)
    r_total = suite.reward_total(completions, **kwargs)

    # Batch memoization guarantees the evaluator ran strictly ONCE (only for c4b5)
    assert counter.calls == 1

    # Pre-weighted component sums equal R_total exactly (ML-SRS §4.2: 0.15/0.25/0.45/0.15)
    assert r_schema == pytest.approx([0.15, 0.15, 0.15, 0.0])
    assert r_legal[0] == pytest.approx(0.25)
    assert r_legal[1] == pytest.approx(0.25)
    assert r_legal[2] == 0.0
    assert r_legal[3] == 0.0
    assert r_tactics[0] == pytest.approx(0.45)
    assert 0.25 < r_tactics[1] < 0.30  # 0.45 * exp(-50/100) ~= 0.2729
    assert r_tactics[2] == 0.0
    assert r_tactics[3] == 0.0
    assert r_motifs[0] == pytest.approx(0.15)
    assert r_motifs[3] == 0.0
    for i in range(4):
        assert r_schema[i] + r_legal[i] + r_tactics[i] + r_motifs[i] == pytest.approx(r_total[i])
    assert r_total[0] == pytest.approx(1.0)
    assert r_total[3] == 0.0
    assert r_total[0] > r_total[1] > r_total[2] > r_total[3]


def test_cached_move_evaluator_deduplicates_identical_rollouts() -> None:
    counter = CountingEvaluator({"c4b5": 45.0})
    cached = CachedMoveEvaluator(counter)
    board = chess.Board(ITALIAN_FEN)

    assert cached.compute_cpl(board, "f3g5", "c4b5") == 45.0
    assert cached.compute_cpl(board, "f3g5", "c4b5") == 45.0
    assert cached.compute_cpl(board, "f3g5", "f3g5") == 0.0
    assert counter.calls == 1


def test_grpo_reward_suite_integration_with_stockfish() -> None:
    sf_path = resolve_stockfish_path("stockfish")
    if sf_path is None:
        pytest.skip("Stockfish binary not installed in environment")

    puzzle = PuzzleRecord(
        puzzle_id="mate1",
        puzzle_fen=MATE_IN_ONE_FEN,
        setup_move="h8g8",
        best_move="d1d8",
        principal_variation=["d1d8"],
        rating=1100,
        elo_band="1000-1400",
        tactical_motifs=["backRankMate", "mateIn1"],
        zobrist_hash=compute_zobrist_hash(MATE_IN_ONE_FEN),
    )
    mate_json = _make_json("d1d8", ["d1d8"], ["backRankMate", "mateIn1"])
    non_mate_json = _make_json("g1f1", ["g1f1"], ["backRankMate"])

    with StockfishOracle(sf_path, depth=8, nodes=15_000, threads=1) as oracle:
        suite = VerifiableChessRewardSuite(evaluator=oracle, weights=RewardWeights())
        totals = suite.reward_total(
            [mate_json, non_mate_json],
            puzzle_id=[puzzle.puzzle_id, puzzle.puzzle_id],
            puzzle_fen=[puzzle.puzzle_fen, puzzle.puzzle_fen],
            setup_move=[puzzle.setup_move, puzzle.setup_move],
            best_move=[puzzle.best_move, puzzle.best_move],
            principal_variation=[puzzle.principal_variation, puzzle.principal_variation],
            rating=[puzzle.rating, puzzle.rating],
            elo_band=[puzzle.elo_band, puzzle.elo_band],
            tactical_motifs=[puzzle.tactical_motifs, puzzle.tactical_motifs],
            zobrist_hash=[puzzle.zobrist_hash, puzzle.zobrist_hash],
        )
    assert totals[0] == pytest.approx(1.0)
    assert totals[1] < 0.6


def test_launch_sagemaker_grpo_packages_tarball_and_spec(tmp_path: Path) -> None:
    scripts_dir = Path(__file__).resolve().parent.parent / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import launch_sagemaker_grpo as launcher

    repo_root = Path(__file__).resolve().parent.parent
    tar_path = tmp_path / "sourcedir.tar.gz"
    bundled = launcher.package_grpo_source_tarball(repo_root, tar_path)

    assert "sagemaker_grpo_entry.py" in bundled
    assert "configs/grpo.yaml" in bundled
    assert "src/zugzwang/train/grpo.py" in bundled
    with tarfile.open(tar_path, "r:gz") as tar:
        names = set(tar.getnames())
    assert "sagemaker_grpo_entry.py" in names
    assert "requirements.txt" in names

    spec = launcher.build_grpo_training_job_spec(
        job_name="zugzwang-grpo-smoke-test",
        role_arn="arn:aws:iam::123456789012:role/TestRole",
        bucket="test-bucket",
        base_model_s3_uri="s3://test-bucket/outputs/exp03/model.tar.gz",
        image_uri="123.dkr.ecr.us-east-2.amazonaws.com/pytorch:latest",
        smoke_test=True,
    )
    assert spec["HyperParameters"]["sagemaker_program"] == "sagemaker_grpo_entry.py"
    assert spec["HyperParameters"]["smoke-test"] == "true"
    assert spec["InputDataConfig"][0]["DataSource"]["S3DataSource"]["S3Uri"].endswith(
        "datasets/v3-grpo/train.jsonl"
    )
    assert spec["EnableManagedSpotTraining"] is True
