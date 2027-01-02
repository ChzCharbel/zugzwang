"""Deterministic python-chess legality guardrail and constrained retry prompt builder."""

from __future__ import annotations

from dataclasses import dataclass

import chess

from zugzwang.board import check_pv_legality
from zugzwang.eval.reward import parse_analysis_json
from zugzwang.schema import TacticalAnalysis
from zugzwang.train.prepare_sft import generate_factual_explanation


@dataclass(frozen=True)
class GuardrailCheck:
    """Result of verifying a raw LLM completion against Pydantic schema and chess rules."""

    analysis: TacticalAnalysis | None
    failure_reason: str | None
    illegal_move_detected: bool = False

    @property
    def is_valid(self) -> bool:
        return self.analysis is not None and self.failure_reason is None


def validate_model_output(raw_output: str, board: chess.Board) -> GuardrailCheck:
    """Verify strict JSON schema compliance and python-chess best_move legality (NFR-03)."""
    analysis = parse_analysis_json(raw_output)
    if analysis is None:
        return GuardrailCheck(
            analysis=None,
            failure_reason="Output failed strict TacticalAnalysis JSON schema validation.",
            illegal_move_detected=False,
        )

    best_legal, legal_pv, total_pv = check_pv_legality(
        board,
        analysis.best_move,
        analysis.principal_variation,
    )
    if not best_legal:
        return GuardrailCheck(
            analysis=None,
            failure_reason=(
                f"Proposed best_move '{analysis.best_move}' is illegal on the given board."
            ),
            illegal_move_detected=True,
        )

    # Guarantee 100% sequential legality across the returned principal_variation prefix
    # and re-ground the explanation if hallucinated PV[1..2] moves were stripped or checkmate
    # was misdescribed by the LLM.
    sim_after_best = board.copy(stack=False)
    sim_after_best.push(chess.Move.from_uci(analysis.best_move))
    missed_mate = sim_after_best.is_checkmate() and "mate" not in analysis.explanation.lower()

    if legal_pv < total_pv or missed_mate:
        verified_pv = analysis.principal_variation[: max(1, legal_pv)]
        grounded_explanation = generate_factual_explanation(
            board,
            analysis.best_move,
            verified_pv,
            analysis.tactical_motifs,
            seed_key=board.fen(),
        )
        analysis = analysis.model_copy(
            update={
                "principal_variation": verified_pv,
                "explanation": grounded_explanation,
            }
        )

    return GuardrailCheck(analysis=analysis, failure_reason=None, illegal_move_detected=False)


def build_guardrail_retry_prompt(
    original_board_prompt: str,
    board: chess.Board,
    failure_reason: str,
) -> str:
    """Construct a targeted constrained retry prompt enumerating all legal UCI moves."""
    legal_moves = sorted(move.uci() for move in board.legal_moves)
    legal_str = ", ".join(legal_moves)
    return (
        f"{original_board_prompt}\n\n"
        f"IMPORTANT CORRECTION: Your previous response was rejected because: {failure_reason}\n"
        f"You MUST choose best_move strictly from this verified list of legal UCI moves:\n"
        f"[{legal_str}]\n"
        "Also ensure principal_variation[0] equals best_move and return ONLY a single valid "
        "TacticalAnalysis JSON object with no markdown."
    )
