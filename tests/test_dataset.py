"""Unit tests for Lichess puzzle ingestion, Zobrist deduplication, and stratified splits."""

from __future__ import annotations

import csv
from pathlib import Path

import chess
import pytest

from zugzwang.board import compute_zobrist_hash
from zugzwang.data.build_dataset import (
    PuzzleRecord,
    build_dataset_from_file,
    deduplicate_by_zobrist,
    download_lichess_puzzles,
    parse_lichess_row,
    stratified_split,
    verify_no_zobrist_leakage,
)

# Starting position: setup move e2e4 -> puzzle starts with Black to move, e7e5 g1f3 b8c6
START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def _make_lichess_row(
    puzzle_id: str,
    *,
    fen: str = START_FEN,
    moves: str = "e2e4 e7e5 g1f3 b8c6",
    rating: int = 1500,
    popularity: int = 90,
    nb_plays: int = 500,
    themes: str = "short fork middlegame",
) -> dict[str, str]:
    return {
        "PuzzleId": puzzle_id,
        "FEN": fen,
        "Moves": moves,
        "Rating": str(rating),
        "RatingDeviation": "75",
        "Popularity": str(popularity),
        "NbPlays": str(nb_plays),
        "Themes": themes,
        "GameUrl": "https://lichess.org/example",
        "OpeningTags": "",
    }


def test_parse_lichess_row_applies_setup_move_and_extracts_pv() -> None:
    row = _make_lichess_row("p001")
    record = parse_lichess_row(row)
    assert record is not None
    assert record.puzzle_id == "p001"
    assert record.setup_move == "e2e4"
    assert record.best_move == "e7e5"
    assert record.principal_variation == ["e7e5", "g1f3", "b8c6"]
    assert record.elo_band == "1400-1800"
    assert record.tactical_motifs == ["fork"]

    # Resulting puzzle_fen must have Black to move after 1. e4
    expected_board = chess.Board(START_FEN)
    expected_board.push_uci("e2e4")
    assert record.puzzle_fen == expected_board.fen()
    assert record.zobrist_hash == compute_zobrist_hash(expected_board)


def test_parse_lichess_row_filters_low_quality_and_illegal_rows() -> None:
    assert parse_lichess_row(_make_lichess_row("low_pop", popularity=10)) is None
    assert parse_lichess_row(_make_lichess_row("low_plays", nb_plays=5)) is None
    assert parse_lichess_row(_make_lichess_row("low_elo", rating=700)) is None
    assert parse_lichess_row(_make_lichess_row("no_motif", themes="short opening")) is None
    assert parse_lichess_row(_make_lichess_row("bad_setup", moves="e2e5 e7e5")) is None
    assert parse_lichess_row(_make_lichess_row("bad_pv", moves="e2e4 e7e1")) is None


def _make_distinct_records(count_per_band: int) -> list[PuzzleRecord]:
    """Generate distinct legal board states across all 4 Elo bands."""
    ratings = [1150, 1550, 1950, 2350]
    bands = ["1000-1400", "1400-1800", "1800-2200", "2200+"]
    base_board = chess.Board()
    legal_first_moves = list(base_board.legal_moves)

    records: list[PuzzleRecord] = []
    idx = 0
    for first in legal_first_moves:
        b1 = base_board.copy()
        b1.push(first)
        for reply in list(b1.legal_moves)[:4]:
            if len(records) >= count_per_band * 4:
                return records
            b2 = b1.copy()
            b2.push(reply)
            best = next(iter(b2.legal_moves)).uci()
            band_i = idx % 4
            records.append(
                PuzzleRecord(
                    puzzle_id=f"pz_{idx:04d}",
                    puzzle_fen=b2.fen(),
                    setup_move=reply.uci(),
                    best_move=best,
                    principal_variation=[best],
                    rating=ratings[band_i],
                    elo_band=bands[band_i],
                    tactical_motifs=["fork"],
                    zobrist_hash=compute_zobrist_hash(b2),
                )
            )
            idx += 1
    return records


def test_deduplicate_and_stratified_split_enforces_zero_leakage() -> None:
    records = _make_distinct_records(count_per_band=10)
    # Add exact duplicate Zobrist states to ensure deduplication removes them before split
    duplicated = [*records, records[0], records[1], records[2]]
    assert len(deduplicate_by_zobrist(duplicated)) == len(records)

    splits = stratified_split(duplicated, train_size=24, val_size=8, test_size=8, seed=42)
    assert len(splits["train"]) == 24
    assert len(splits["val"]) == 8
    assert len(splits["test"]) == 8
    verify_no_zobrist_leakage(splits)

    # Test split should be evenly stratified (2 per Elo band)
    test_bands = [r.elo_band for r in splits["test"]]
    for band in ("1000-1400", "1400-1800", "1800-2200", "2200+"):
        assert test_bands.count(band) == 2

    # Determinism check with identical seed
    splits_again = stratified_split(duplicated, train_size=24, val_size=8, test_size=8, seed=42)
    assert [r.puzzle_id for r in splits["test"]] == [r.puzzle_id for r in splits_again["test"]]


def test_verify_no_zobrist_leakage_raises_on_overlap() -> None:
    records = _make_distinct_records(count_per_band=2)
    with pytest.raises(ValueError, match="Zobrist leakage detected"):
        verify_no_zobrist_leakage({"train": records[:4], "test": [records[0], records[4]]})


def test_build_dataset_from_csv_writes_jsonl_and_manifest(tmp_path: Path) -> None:
    csv_path = tmp_path / "sample.csv"
    cfg_path = tmp_path / "data.yaml"
    out_dir = tmp_path / "processed"

    cfg_path.write_text(
        "\n".join(
            [
                "source:",
                "  min_popularity: 75",
                "  min_nb_plays: 100",
                "seed: 7",
                "elo_bands:",
                '  - name: "1000-1400"',
                "    min_rating: 1000",
                "    max_rating: 1399",
                '  - name: "1400-1800"',
                "    min_rating: 1400",
                "    max_rating: 1799",
                "splits:",
                "  train: 4",
                "  val: 2",
                "  test: 2",
            ]
        ),
        encoding="utf-8",
    )

    # Build 8 valid distinct Lichess rows (4 in each band)
    board = chess.Board()
    rows: list[dict[str, str]] = []
    for idx, move in enumerate(list(board.legal_moves)[:8]):
        b_after = board.copy()
        b_after.push(move)
        reply = next(iter(b_after.legal_moves)).uci()
        rating = 1200 if idx < 4 else 1600
        rows.append(
            _make_lichess_row(
                f"csv_{idx}",
                fen=START_FEN,
                moves=f"{move.uci()} {reply}",
                rating=rating,
                themes="pin fork",
            )
        )

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    manifest = build_dataset_from_file(csv_path, out_dir, cfg_path)
    assert (out_dir / "train.jsonl").exists()
    assert (out_dir / "val.jsonl").exists()
    assert (out_dir / "test.jsonl").exists()
    assert (out_dir / "manifest.json").exists()
    assert manifest["splits"]["test"]["count"] == 2


def test_build_dataset_streams_zst_archive(tmp_path: Path) -> None:
    """Verify streaming .csv.zst decompression end-to-end when zstd is available."""
    try:
        from compression import zstd as stdlib_zstd
    except ImportError:
        stdlib_zstd = None

    if stdlib_zstd is None:
        pytest.importorskip("zstandard")

    zst_path = tmp_path / "sample.csv.zst"
    cfg_path = tmp_path / "data.yaml"
    out_dir = tmp_path / "processed_zst"

    cfg_path.write_text(
        "\n".join(
            [
                "source:",
                "  min_popularity: 75",
                "  min_nb_plays: 100",
                "seed: 11",
                "elo_bands:",
                '  - name: "1000-1400"',
                "    min_rating: 1000",
                "    max_rating: 1399",
                "splits:",
                "  train: 2",
                "  val: 1",
                "  test: 1",
            ]
        ),
        encoding="utf-8",
    )

    board = chess.Board()
    rows: list[dict[str, str]] = []
    for idx, move in enumerate(list(board.legal_moves)[:4]):
        b_after = board.copy()
        b_after.push(move)
        reply = next(iter(b_after.legal_moves)).uci()
        rows.append(
            _make_lichess_row(
                f"zst_{idx}",
                fen=START_FEN,
                moves=f"{move.uci()} {reply}",
                rating=1200,
                themes="fork",
            )
        )

    csv_buf = tmp_path / "plain.csv"
    with csv_buf.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    raw_bytes = csv_buf.read_bytes()
    if stdlib_zstd is not None:
        zst_path.write_bytes(stdlib_zstd.compress(raw_bytes))
    else:
        import zstandard

        zst_path.write_bytes(zstandard.ZstdCompressor().compress(raw_bytes))

    manifest = build_dataset_from_file(zst_path, out_dir, cfg_path)
    assert manifest["splits"]["train"]["count"] == 2
    assert manifest["splits"]["val"]["count"] == 1
    assert manifest["splits"]["test"]["count"] == 1


def test_download_lichess_puzzles_caches_and_writes_atomically(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io

    dest = tmp_path / "raw" / "lichess_db_puzzle.csv.zst"
    calls = {"count": 0}

    class FakeResponse(io.BytesIO):
        headers = {"Content-Length": "11"}

        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    def fake_urlopen(req: object, timeout: float = 120) -> FakeResponse:
        calls["count"] += 1
        return FakeResponse(b"fake-zst-ok")

    monkeypatch.setattr("zugzwang.data.build_dataset.urllib_request.urlopen", fake_urlopen)

    # First call downloads atomically and cleans up .part file
    result = download_lichess_puzzles("https://example.test/puzzles.csv.zst", dest)
    assert result == dest
    assert dest.read_bytes() == b"fake-zst-ok"
    assert not (dest.parent / f"{dest.name}.part").exists()
    assert calls["count"] == 1

    # Second call uses cache without hitting network
    download_lichess_puzzles("https://example.test/puzzles.csv.zst", dest)
    assert calls["count"] == 1

    # force=True bypasses cache
    download_lichess_puzzles("https://example.test/puzzles.csv.zst", dest, force=True)
    assert calls["count"] == 2
