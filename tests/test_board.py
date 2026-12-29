"""Unit tests for FEN parsing, Zobrist hashing, ASCII rendering, and PV legality."""

from __future__ import annotations

import chess
import pytest

from zugzwang.board import (
    BoardError,
    check_pv_legality,
    compute_zobrist_hash,
    format_board_prompt,
    normalize_fen,
    parse_fen,
    render_ascii_board,
)

STARTING_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
ITALIAN_FEN = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"
FOOLS_MATE_FEN = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"


def test_parse_and_normalize_valid_fen() -> None:
    board = parse_fen(f"  {STARTING_FEN}  ")
    assert board.turn == chess.WHITE
    assert normalize_fen(STARTING_FEN) == STARTING_FEN


@pytest.mark.parametrize(
    "bad_fen",
    [
        "",
        "   ",
        "not a valid fen string",
        "8/8/8/8/8/8/8/8 w - - 0 1",  # Missing both kings -> invalid board
        FOOLS_MATE_FEN,  # Checkmate -> terminal position
    ],
)
def test_parse_fen_rejects_invalid_or_terminal_positions(bad_fen: str) -> None:
    with pytest.raises(BoardError):
        parse_fen(bad_fen)


def test_zobrist_hash_ignores_move_counters_and_matches_transpositions() -> None:
    # Same board state reached with different halfmove/fullmove clocks
    fen_a = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 1"
    fen_b = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 6 12"
    assert compute_zobrist_hash(fen_a) == compute_zobrist_hash(fen_b)
    assert len(compute_zobrist_hash(fen_a)) == 16

    # Transposition: 1. e4 e5 2. Nf3 Nc6  vs  1. Nf3 Nc6 2. e4 e5
    b1 = chess.Board()
    for move in ["e2e4", "e7e5", "g1f3", "b8c6"]:
        b1.push_uci(move)

    b2 = chess.Board()
    for move in ["g1f3", "b8c6", "e2e4", "e7e5"]:
        b2.push_uci(move)

    assert compute_zobrist_hash(b1) == compute_zobrist_hash(b2)


def test_zobrist_hash_changes_on_turn_or_castling_rights() -> None:
    fen_white = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"
    fen_black = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4"
    fen_no_castle = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w - - 4 4"

    assert compute_zobrist_hash(fen_white) != compute_zobrist_hash(fen_black)
    assert compute_zobrist_hash(fen_white) != compute_zobrist_hash(fen_no_castle)


def test_render_ascii_board_contains_ranks_files_and_metadata() -> None:
    rendered = render_ascii_board(ITALIAN_FEN)
    lines = rendered.splitlines()
    assert len(lines) == 10
    assert lines[0] == "8 | r . b q k . . r"
    assert lines[7] == "1 | R N B Q K . . R"
    assert lines[8] == "    a b c d e f g h"
    assert lines[9] == "Turn: White | Castling: KQkq | En passant: -"


def test_format_board_prompt_variants() -> None:
    raw = format_board_prompt(ITALIAN_FEN, representation="raw_fen")
    assert "FEN:" in raw
    assert "Side to move: White" in raw
    assert "a b c d e f g h" not in raw

    with_ascii = format_board_prompt(ITALIAN_FEN, representation="fen_plus_ascii")
    assert "FEN:" in with_ascii
    assert "Board:" in with_ascii
    assert "a b c d e f g h" in with_ascii


def test_check_pv_legality_valid_and_invalid_continuations() -> None:
    # Full 3-ply legal sequence from Italian Game
    assert check_pv_legality(ITALIAN_FEN, "f3g5", ["f3g5", "e8g8", "c4f7"]) == (True, 3, 3)

    # First move legal, second move illegal (stops counting at first illegal ply)
    assert check_pv_legality(ITALIAN_FEN, "f3g5", ["f3g5", "e8e5", "c4f7"]) == (True, 1, 3)

    # Illegal best move immediately returns (False, 0, total)
    assert check_pv_legality(ITALIAN_FEN, "f3h8", ["f3h8", "e8g8"]) == (False, 0, 2)

    # Malformed UCI string
    assert check_pv_legality(ITALIAN_FEN, "Ng5", ["Ng5"]) == (False, 0, 1)
