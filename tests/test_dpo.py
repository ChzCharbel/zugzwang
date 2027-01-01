"""Unit tests for Stage 2A on-policy Stockfish DPO mining, path resolution, and training."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

import chess
import pytest

from zugzwang.board import compute_zobrist_hash
from zugzwang.data.build_dataset import PuzzleRecord
from zugzwang.train.dpo import (
    load_dpo_config,
    load_dpo_jsonl,
    resolve_base_model_dir,
    resolve_dpo_paths,
)
from zugzwang.train.mine_dpo_pairs import select_preference_pair, select_stratified_puzzles

ITALIAN_FEN = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"


class StubEvaluator:
    def __init__(self, cpl_by_move: dict[str, float]) -> None:
        self.cpl_by_move = cpl_by_move

    def compute_cpl(
        self,
        board: chess.Board,
        optimal_move_uci: str,
        candidate_move_uci: str,
    ) -> float:
        return self.cpl_by_move.get(candidate_move_uci, 250.0)


def _sample_puzzle() -> PuzzleRecord:
    return PuzzleRecord(
        puzzle_id="p_dpo",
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


def test_select_preference_pair_prefers_valid_json_illegal_hard_negative() -> None:
    puzzle = _sample_puzzle()
    gt_json = _make_json()
    illegal_valid_json = _make_json(best_move="f3h8", pv=["f3h8"])
    broken_json = "```json broken"

    pair = select_preference_pair(
        puzzle,
        gt_json,
        [broken_json, illegal_valid_json],
        evaluator=StubEvaluator({}),
    )
    assert pair is not None
    assert pair["chosen_source"] == "ground_truth"
    assert pair["rejected_type"] == "illegal_move"
    assert pair["rejected"][0]["content"] == illegal_valid_json
    assert pair["reward_margin"] >= 0.25


def test_select_preference_pair_uses_on_policy_chosen_and_blunder_rejected() -> None:
    puzzle = _sample_puzzle()
    gt_json = _make_json()
    on_policy_exact = _make_json(best_move="f3g5", pv=["f3g5", "e8g8", "c4f7"])
    blunder = _make_json(best_move="c4b5", pv=["c4b5"])

    pair = select_preference_pair(
        puzzle,
        gt_json,
        [on_policy_exact, blunder],
        evaluator=StubEvaluator({"c4b5": 300.0}),
    )
    assert pair is not None
    assert pair["chosen_source"] == "on_policy"
    assert pair["chosen_reward"] == pytest.approx(1.0)
    assert pair["rejected_type"] == "high_cpl_blunder"
    assert pair["reward_margin"] >= 0.45


def test_select_preference_pair_skips_when_all_samples_match_chosen() -> None:
    puzzle = _sample_puzzle()
    gt_json = _make_json()
    pair = select_preference_pair(puzzle, gt_json, [gt_json, gt_json], evaluator=StubEvaluator({}))
    assert pair is None


def test_select_stratified_puzzles_balances_bands() -> None:
    bands = ["1000-1400", "1400-1800", "1800-2200", "2200+"]
    puzzles = [
        PuzzleRecord(
            puzzle_id=f"p_{i}",
            puzzle_fen=ITALIAN_FEN,
            setup_move="g8f6",
            best_move="f3g5",
            principal_variation=["f3g5"],
            rating=1200 + (i % 4) * 400,
            elo_band=bands[i % 4],
            tactical_motifs=["fork"],
            zobrist_hash=compute_zobrist_hash(ITALIAN_FEN),
        )
        for i in range(40)
    ]
    chosen = select_stratified_puzzles(puzzles, total_count=12, seed=42)
    assert len(chosen) == 12
    for band in bands:
        assert sum(1 for p in chosen if p.elo_band == band) == 3


def test_resolve_base_model_dir_extracts_sagemaker_tarball(tmp_path: Path) -> None:
    src_dir = tmp_path / "src_bundle"
    (src_dir / "merged").mkdir(parents=True)
    (src_dir / "merged" / "config.json").write_text('{"model_type": "qwen2"}', encoding="utf-8")

    tar_dir = tmp_path / "channel"
    tar_dir.mkdir()
    tar_path = tar_dir / "model.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(src_dir / "merged", arcname="merged")

    extract_root = tmp_path / "extracted"
    resolved = resolve_base_model_dir(tar_dir, extract_root)
    assert Path(resolved) == extract_root / "merged"
    assert (Path(resolved) / "config.json").is_file()


def test_dpo_config_and_sagemaker_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = load_dpo_config(Path("configs/dpo.yaml"))
    assert cfg["training"]["beta"] == 0.1
    assert cfg["qlora"]["r"] == 16

    base_dir = tmp_path / "base"
    (base_dir / "merged").mkdir(parents=True)
    (base_dir / "merged" / "config.json").write_text("{}", encoding="utf-8")

    monkeypatch.setenv("SM_CHANNEL_TRAIN", str(tmp_path / "train"))
    monkeypatch.setenv("SM_CHANNEL_VAL", str(tmp_path / "val"))
    monkeypatch.setenv("SM_CHANNEL_BASE_MODEL", str(base_dir))
    monkeypatch.setenv("SM_MODEL_DIR", str(tmp_path / "out"))

    paths = resolve_dpo_paths(cfg)
    assert paths.train_file == tmp_path / "train" / "train_dpo.jsonl"
    assert paths.val_file == tmp_path / "val" / "val_dpo.jsonl"
    assert paths.base_model == str(base_dir / "merged")
    assert paths.output_dir == tmp_path / "out"


def test_load_dpo_jsonl_validates_keys(tmp_path: Path) -> None:
    good = tmp_path / "good.jsonl"
    good.write_text(
        json.dumps(
            {
                "prompt": [{"role": "user", "content": "FEN"}],
                "chosen": [{"role": "assistant", "content": "{}"}],
                "rejected": [{"role": "assistant", "content": "{}"}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    rows = load_dpo_jsonl(good)
    assert len(rows) == 1

    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"prompt": [{"role": "user", "content": "x"}]}) + "\n")
    with pytest.raises(ValueError, match="rejected|chosen"):
        load_dpo_jsonl(bad)
