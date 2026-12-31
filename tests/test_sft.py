"""Unit tests for Stage 1 SFT data preparation, factual explanations, and trainer config."""

from __future__ import annotations

import json
from pathlib import Path

import chess
import pytest

from zugzwang.board import compute_zobrist_hash
from zugzwang.data.build_dataset import PuzzleRecord
from zugzwang.eval.reward import resolve_stockfish_path, score_response
from zugzwang.schema import EvalBucket, TacticalAnalysis
from zugzwang.train.prepare_sft import (
    build_sft_example,
    cp_to_eval_bucket,
    generate_factual_explanation,
    prepare_sft_split,
)
from zugzwang.train.sft import (
    find_latest_checkpoint,
    load_jsonl_messages,
    load_sft_config,
    resolve_training_paths,
)

ITALIAN_FEN = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"
MATE_IN_ONE_FEN = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"


@pytest.mark.parametrize(
    ("cp", "expected"),
    [
        (500, EvalBucket.WINNING_WHITE),
        (250, EvalBucket.WINNING_WHITE),
        (120, EvalBucket.ADVANTAGE_WHITE),
        (75, EvalBucket.ADVANTAGE_WHITE),
        (0, EvalBucket.EQUAL),
        (-74, EvalBucket.EQUAL),
        (-75, EvalBucket.ADVANTAGE_BLACK),
        (-249, EvalBucket.ADVANTAGE_BLACK),
        (-250, EvalBucket.WINNING_BLACK),
        (-1000, EvalBucket.WINNING_BLACK),
    ],
)
def test_cp_to_eval_bucket_boundaries(cp: int, expected: EvalBucket) -> None:
    assert cp_to_eval_bucket(cp) == expected


def test_generate_factual_explanation_covers_mate_and_captures() -> None:
    mate_board = chess.Board(MATE_IN_ONE_FEN)
    mate_text = generate_factual_explanation(
        mate_board,
        "h5f7",
        ["h5f7"],
        ["mateIn1", "kingsideAttack"],
        seed_key="mate_test",
    )
    assert "Qxf7#" in mate_text
    assert "h5f7" in mate_text
    assert 15 <= len(mate_text) <= 300
    assert "```" not in mate_text

    italian_board = chess.Board(ITALIAN_FEN)
    normal_text = generate_factual_explanation(
        italian_board,
        "f3g5",
        ["f3g5", "e8g8", "c4f7"],
        ["kingsideAttack", "fork"],
        seed_key="italian_test",
    )
    assert "Ng5" in normal_text
    assert "f3g5" in normal_text
    assert 15 <= len(normal_text) <= 300


def test_build_sft_example_achieves_perfect_oracle_reward() -> None:
    puzzle = PuzzleRecord(
        puzzle_id="p_perfect",
        puzzle_fen=ITALIAN_FEN,
        setup_move="g8f6",
        best_move="f3g5",
        principal_variation=["f3g5", "e8g8", "c4f7"],
        rating=1650,
        elo_band="1400-1800",
        tactical_motifs=["kingsideAttack", "fork"],
        zobrist_hash=compute_zobrist_hash(ITALIAN_FEN),
    )

    example = build_sft_example(puzzle, EvalBucket.WINNING_WHITE, representation="fen_plus_ascii")
    messages = example["messages"]
    assert isinstance(messages, list)
    assert len(messages) == 3
    assert [m["role"] for m in messages] == ["system", "user", "assistant"]
    assert "Board:" in messages[1]["content"]

    assistant_json = messages[2]["content"]
    TacticalAnalysis.model_validate_json(assistant_json)

    # Ground-truth SFT target must achieve a perfect 1.000 reward under our own oracle
    breakdown = score_response(assistant_json, puzzle)
    assert breakdown.r_schema == 1.0
    assert breakdown.r_legal == pytest.approx(1.0)
    assert breakdown.r_tactics == 1.0
    assert breakdown.r_motifs == pytest.approx(1.0)
    assert breakdown.r_total == pytest.approx(1.0)


@pytest.mark.skipif(resolve_stockfish_path() is None, reason="Stockfish binary not found")
def test_prepare_sft_split_integration_with_stockfish(tmp_path: Path) -> None:
    p1 = PuzzleRecord(
        puzzle_id="p_mate1",
        puzzle_fen=MATE_IN_ONE_FEN,
        setup_move="g8f6",
        best_move="h5f7",
        principal_variation=["h5f7"],
        rating=1100,
        elo_band="1000-1400",
        tactical_motifs=["mateIn1"],
        zobrist_hash=compute_zobrist_hash(MATE_IN_ONE_FEN),
    )
    in_path = tmp_path / "val.jsonl"
    out_path = tmp_path / "val_sft.jsonl"
    in_path.write_text(p1.model_dump_json() + "\n", encoding="utf-8")

    info = prepare_sft_split(
        in_path,
        out_path,
        representation="fen_plus_ascii",
        depth=8,
        nodes=10_000,
        workers=1,
    )
    assert info["count"] == 1
    assert info["eval_bucket_distribution"] == {"winning_white": 1}

    rows = load_jsonl_messages(out_path)
    assert len(rows) == 1
    assert rows[0]["completion"][0]["role"] == "assistant"
    parsed = TacticalAnalysis.model_validate_json(rows[0]["completion"][0]["content"])
    assert parsed.best_move == "h5f7"
    assert parsed.eval_bucket == EvalBucket.WINNING_WHITE


def test_sft_config_and_sagemaker_env_path_resolution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = load_sft_config(Path("configs/sft.yaml"))
    assert cfg["model"]["base_model_id"] == "Qwen/Qwen2.5-3B-Instruct"
    assert cfg["qlora"]["r"] == 32

    monkeypatch.setenv("SM_CHANNEL_TRAIN", str(tmp_path / "train"))
    monkeypatch.setenv("SM_CHANNEL_VAL", str(tmp_path / "val"))
    monkeypatch.setenv("SM_MODEL_DIR", str(tmp_path / "model"))

    paths = resolve_training_paths()
    assert paths.train_file == tmp_path / "train" / "train_sft.jsonl"
    assert paths.val_file == tmp_path / "val" / "val_sft.jsonl"
    assert paths.output_dir == tmp_path / "model"

    # Explicit CLI overrides win over SageMaker env vars
    custom_train = tmp_path / "custom.jsonl"
    paths_override = resolve_training_paths(train_file=custom_train)
    assert paths_override.train_file == custom_train


def test_load_jsonl_messages_rejects_malformed_turns(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"messages": [{"role": "user", "content": "hi"}]}) + "\n")
    with pytest.raises(ValueError, match="3-turn"):
        load_jsonl_messages(bad)


def test_find_latest_checkpoint_picks_highest_step(tmp_path: Path) -> None:
    assert find_latest_checkpoint(tmp_path) is None
    (tmp_path / "checkpoint-250").mkdir()
    (tmp_path / "checkpoint-1000").mkdir()
    (tmp_path / "checkpoint-500").mkdir()
    (tmp_path / "not-a-checkpoint").mkdir()
    assert find_latest_checkpoint(tmp_path) == str(tmp_path / "checkpoint-1000")
