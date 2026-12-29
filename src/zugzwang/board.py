"""Chess board parsing, normalization, Zobrist hashing, and prompt rendering."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import chess
import chess.polyglot

BoardRepresentation = Literal["raw_fen", "fen_plus_ascii"]


class BoardError(ValueError):
    """Raised when a FEN string is malformed, illegal, or terminal."""


def parse_fen(fen: str) -> chess.Board:
    """Parse and validate a non-terminal chess position from a FEN string."""
    cleaned = fen.strip()
    if not cleaned:
        raise BoardError("FEN string must not be empty.")

    try:
        board = chess.Board(cleaned)
    except ValueError as exc:
        raise BoardError(f"Invalid FEN syntax: {exc}") from exc

    if not board.is_valid():
        raise BoardError(f"Illegal board position: {cleaned}")

    if board.is_game_over() or not any(board.legal_moves):
        raise BoardError("Position is terminal (no legal moves remaining).")

    return board


def normalize_fen(fen: str) -> str:
    """Return the canonical 6-field FEN representation for a valid non-terminal board."""
    return parse_fen(fen).fen()


def compute_zobrist_hash(board_or_fen: chess.Board | str) -> str:
    """Compute a canonical 16-character lowercase hex 64-bit Polyglot Zobrist hash.

    Halfmove and fullmove counters are excluded by Zobrist hashing, so transpositions
    reaching the identical playable board state share the same hash.
    """
    board = parse_fen(board_or_fen) if isinstance(board_or_fen, str) else board_or_fen
    digest = chess.polyglot.zobrist_hash(board)
    return f"{digest:016x}"


def render_ascii_board(board_or_fen: chess.Board | str) -> str:
    """Render a coordinate-labeled 8x8 ASCII board with turn, castling, and en passant."""
    board = parse_fen(board_or_fen) if isinstance(board_or_fen, str) else board_or_fen

    rows: list[str] = []
    for rank in range(7, -1, -1):
        squares: list[str] = []
        for file_idx in range(8):
            piece = board.piece_at(chess.square(file_idx, rank))
            squares.append(piece.symbol() if piece is not None else ".")
        rows.append(f"{rank + 1} | {' '.join(squares)}")

    rows.append("    a b c d e f g h")

    turn = "White" if board.turn == chess.WHITE else "Black"
    castling = board.castling_xfen()
    ep_square = chess.square_name(board.ep_square) if board.ep_square is not None else "-"
    rows.append(f"Turn: {turn} | Castling: {castling} | En passant: {ep_square}")

    return "\n".join(rows)


def format_board_prompt(
    fen: str,
    representation: BoardRepresentation = "fen_plus_ascii",
) -> str:
    """Format a validated board position for EXP-00 (raw_fen) or EXP-01 (fen_plus_ascii)."""
    board = parse_fen(fen)
    canonical_fen = board.fen()
    turn = "White" if board.turn == chess.WHITE else "Black"

    if representation == "raw_fen":
        return f"FEN: {canonical_fen}\nSide to move: {turn}"

    if representation == "fen_plus_ascii":
        ascii_grid = render_ascii_board(board)
        return f"FEN: {canonical_fen}\n\nBoard:\n{ascii_grid}"

    raise ValueError(f"Unsupported board representation: {representation}")


def check_pv_legality(
    board_or_fen: chess.Board | str,
    best_move: str,
    principal_variation: Sequence[str],
) -> tuple[bool, int, int]:
    """Check whether best_move and each move in principal_variation are sequentially legal.

    Returns:
        (best_move_is_legal, legal_pv_moves, total_pv_moves)
    """
    board = parse_fen(board_or_fen) if isinstance(board_or_fen, str) else board_or_fen.copy()
    total_pv = len(principal_variation)

    try:
        parsed_best = chess.Move.from_uci(best_move)
    except ValueError:
        return (False, 0, total_pv)

    best_legal = parsed_best in board.legal_moves
    if not best_legal:
        return (False, 0, total_pv)

    sim_board = board.copy(stack=False)
    legal_pv = 0
    for idx, uci_move in enumerate(principal_variation):
        if idx == 0 and uci_move != best_move:
            break
        try:
            move = chess.Move.from_uci(uci_move)
        except ValueError:
            break
        if move not in sim_board.legal_moves:
            break
        sim_board.push(move)
        legal_pv += 1

    return (True, legal_pv, total_pv)
