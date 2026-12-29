"""Strict Pydantic I/O contracts for Zugzwang training, evaluation, and serving."""

from __future__ import annotations

import re
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from zugzwang.board import BoardError, normalize_fen

UCI_MOVE_PATTERN = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$")

TACTICAL_MOTIFS: frozenset[str] = frozenset(
    {
        "advantage",
        "attraction",
        "backRankMate",
        "clearance",
        "crushing",
        "defensiveMove",
        "deflection",
        "discoveredAttack",
        "doubleCheck",
        "endgame",
        "exposedKing",
        "fork",
        "hangingPiece",
        "interference",
        "intermezzo",
        "kingsideAttack",
        "mateIn1",
        "mateIn2",
        "mateIn3",
        "pin",
        "promotion",
        "queensideAttack",
        "quietMove",
        "sacrifice",
        "skewer",
        "smotheredMate",
        "trappedPiece",
        "underPromotion",
        "xRayAttack",
        "zugzwang",
    }
)


class EvalBucket(StrEnum):
    """Coarse position evaluation bucket from White/Black perspective."""

    WINNING_WHITE = "winning_white"
    ADVANTAGE_WHITE = "advantage_white"
    EQUAL = "equal"
    ADVANTAGE_BLACK = "advantage_black"
    WINNING_BLACK = "winning_black"


def _validate_uci_format(move: str) -> str:
    cleaned = move.strip().lower()
    if not UCI_MOVE_PATTERN.match(cleaned):
        raise ValueError(f"Invalid UCI move format: {move!r}")
    return cleaned


class TacticalAnalysis(BaseModel):
    """Strict model output schema enforced in SFT, GRPO/DPO reward, and serving."""

    model_config = ConfigDict(extra="forbid")

    best_move: str = Field(..., description="Optimal legal move in UCI notation (e.g., 'f3g5').")
    principal_variation: list[str] = Field(
        ...,
        min_length=1,
        max_length=3,
        description="1 to 3 sequentially legal UCI moves starting with best_move.",
    )
    tactical_motifs: list[str] = Field(
        ...,
        min_length=1,
        max_length=4,
        description="1 to 4 unique motifs drawn from the controlled Lichess vocabulary.",
    )
    eval_bucket: EvalBucket = Field(..., description="Coarse evaluation bucket for the position.")
    explanation: str = Field(
        ...,
        min_length=15,
        max_length=300,
        description="Concise tactical explanation without markdown code fences.",
    )

    @field_validator("best_move")
    @classmethod
    def validate_best_move(cls, value: str) -> str:
        return _validate_uci_format(value)

    @field_validator("principal_variation")
    @classmethod
    def validate_principal_variation(cls, values: list[str]) -> list[str]:
        return [_validate_uci_format(move) for move in values]

    @field_validator("tactical_motifs")
    @classmethod
    def validate_tactical_motifs(cls, values: list[str]) -> list[str]:
        seen: set[str] = set()
        normalized: list[str] = []
        for motif in values:
            if motif not in TACTICAL_MOTIFS:
                raise ValueError(f"Unknown tactical motif: {motif!r}")
            if motif in seen:
                raise ValueError(f"Duplicate tactical motif: {motif!r}")
            seen.add(motif)
            normalized.append(motif)
        return normalized

    @field_validator("explanation")
    @classmethod
    def validate_explanation(cls, value: str) -> str:
        cleaned = value.strip()
        if "```" in cleaned:
            raise ValueError("Explanation must not contain markdown code fences.")
        if len(cleaned) < 15 or len(cleaned) > 300:
            raise ValueError("Explanation length must be between 15 and 300 characters.")
        return cleaned

    @model_validator(mode="after")
    def validate_pv_starts_with_best_move(self) -> TacticalAnalysis:
        if self.principal_variation[0] != self.best_move:
            raise ValueError("principal_variation[0] must match best_move.")
        return self


class AnalyzeRequest(BaseModel):
    """Input payload for POST /v1/analyze."""

    model_config = ConfigDict(extra="forbid")

    fen: str = Field(..., min_length=10, max_length=120, description="Standard 6-field FEN.")
    bypass_cache: bool = Field(default=False, description="Force fresh inference bypassing Redis.")

    @field_validator("fen")
    @classmethod
    def validate_fen(cls, value: str) -> str:
        try:
            return normalize_fen(value)
        except BoardError as exc:
            raise ValueError(str(exc)) from exc


class AnalyzeResponse(BaseModel):
    """API response envelope returned by POST /v1/analyze."""

    model_config = ConfigDict(extra="forbid")

    analysis: TacticalAnalysis
    cache_hit: bool
    guardrail_triggered: bool
    latency_ms: float = Field(..., ge=0.0)
    model_version: str = Field(..., min_length=1)
    zobrist_hash: str = Field(..., pattern=r"^[0-9a-f]{16}$")
