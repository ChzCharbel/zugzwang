"""Lichess puzzle ingestion, Zobrist deduplication, and stratified split builder."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib import request as urllib_request

import chess
import yaml
from pydantic import BaseModel, ConfigDict, Field

from zugzwang.board import BoardError, check_pv_legality, compute_zobrist_hash, parse_fen
from zugzwang.schema import TACTICAL_MOTIFS


@dataclass(frozen=True)
class EloBand:
    """Inclusive Elo rating bucket used for stratified sampling."""

    name: str
    min_rating: int
    max_rating: int

    def contains(self, rating: int) -> bool:
        return self.min_rating <= rating <= self.max_rating


DEFAULT_ELO_BANDS: tuple[EloBand, ...] = (
    EloBand("1000-1400", 1000, 1399),
    EloBand("1400-1800", 1400, 1799),
    EloBand("1800-2200", 1800, 2199),
    EloBand("2200+", 2200, 4000),
)


class PuzzleRecord(BaseModel):
    """Normalized Lichess puzzle record after applying the opponent setup move."""

    model_config = ConfigDict(extra="forbid")

    puzzle_id: str
    puzzle_fen: str
    setup_move: str
    best_move: str
    principal_variation: list[str] = Field(..., min_length=1, max_length=3)
    rating: int = Field(..., ge=0)
    elo_band: str
    tactical_motifs: list[str] = Field(..., min_length=1)
    zobrist_hash: str = Field(..., pattern=r"^[0-9a-f]{16}$")


def classify_elo_band(
    rating: int,
    elo_bands: Sequence[EloBand] = DEFAULT_ELO_BANDS,
) -> str | None:
    """Map an integer puzzle rating to its configured Elo band name."""
    for band in elo_bands:
        if band.contains(rating):
            return band.name
    return None


def parse_lichess_row(
    row: dict[str, str],
    *,
    min_popularity: int = 75,
    min_nb_plays: int = 100,
    elo_bands: Sequence[EloBand] = DEFAULT_ELO_BANDS,
) -> PuzzleRecord | None:
    """Parse a raw Lichess CSV row into a verified PuzzleRecord.

    Critical Lichess convention:
      - `FEN` is the board state BEFORE the opponent's setup move.
      - `Moves.split()[0]` is the opponent's setup move that creates the tactic.
      - `Moves.split()[1]` is the ground-truth optimal response (`best_move`).
      - `Moves.split()[1:4]` is the 1-to-3 ply `principal_variation`.
    """
    try:
        popularity = int(row["Popularity"])
        nb_plays = int(row["NbPlays"])
        rating = int(row["Rating"])
    except (KeyError, ValueError):
        return None

    if popularity < min_popularity or nb_plays < min_nb_plays:
        return None

    elo_band = classify_elo_band(rating, elo_bands=elo_bands)
    if elo_band is None:
        return None

    raw_themes = row.get("Themes", "").split()
    motifs = sorted({theme for theme in raw_themes if theme in TACTICAL_MOTIFS})
    if not motifs:
        return None

    moves = row.get("Moves", "").strip().lower().split()
    if len(moves) < 2:
        return None

    setup_uci = moves[0]
    pv = moves[1:4]
    best_move = pv[0]

    try:
        pre_board = parse_fen(row["FEN"])
        setup_move = chess.Move.from_uci(setup_uci)
    except (KeyError, BoardError, ValueError):
        return None

    if setup_move not in pre_board.legal_moves:
        return None

    pre_board.push(setup_move)
    puzzle_fen = pre_board.fen()

    try:
        puzzle_board = parse_fen(puzzle_fen)
    except BoardError:
        return None

    best_legal, legal_pv, total_pv = check_pv_legality(puzzle_board, best_move, pv)
    if not best_legal or legal_pv != total_pv:
        return None

    return PuzzleRecord(
        puzzle_id=row["PuzzleId"].strip(),
        puzzle_fen=puzzle_fen,
        setup_move=setup_uci,
        best_move=best_move,
        principal_variation=pv,
        rating=rating,
        elo_band=elo_band,
        tactical_motifs=motifs,
        zobrist_hash=compute_zobrist_hash(puzzle_board),
    )


def deduplicate_by_zobrist(records: Iterable[PuzzleRecord]) -> list[PuzzleRecord]:
    """Keep only the first puzzle seen for each unique 64-bit Zobrist board hash."""
    seen: set[str] = set()
    unique: list[PuzzleRecord] = []
    for record in records:
        if record.zobrist_hash in seen:
            continue
        seen.add(record.zobrist_hash)
        unique.append(record)
    return unique


def verify_no_zobrist_leakage(splits: dict[str, Sequence[PuzzleRecord]]) -> None:
    """Raise ValueError if any two splits share a Zobrist board hash."""
    split_hashes: dict[str, set[str]] = {
        name: {rec.zobrist_hash for rec in recs} for name, recs in splits.items()
    }
    names = list(split_hashes.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = split_hashes[names[i]] & split_hashes[names[j]]
            if overlap:
                raise ValueError(
                    f"Zobrist leakage detected between '{names[i]}' and '{names[j]}': "
                    f"{len(overlap)} overlapping hashes."
                )


def _allocate_band_quotas(
    target_total: int,
    available_per_band: dict[str, int],
) -> dict[str, int]:
    """Allocate a target count as evenly as possible across bands respecting capacity."""
    band_names = sorted(available_per_band.keys())
    quotas = {name: 0 for name in band_names}
    remaining = min(target_total, sum(available_per_band.values()))

    while remaining > 0:
        eligible = [name for name in band_names if quotas[name] < available_per_band[name]]
        if not eligible:
            break
        per_band = max(1, remaining // len(eligible))
        for name in eligible:
            if remaining == 0:
                break
            capacity = available_per_band[name] - quotas[name]
            take = min(per_band, capacity, remaining)
            quotas[name] += take
            remaining -= take

    return quotas


def stratified_split(
    records: Sequence[PuzzleRecord],
    *,
    train_size: int,
    val_size: int,
    test_size: int,
    seed: int = 42,
) -> dict[str, list[PuzzleRecord]]:
    """Deduplicate by Zobrist hash and perform deterministic Elo-stratified splits.

    Allocation order prioritizes locked `test` and `val` splits first, then `train`.
    """
    unique_records = deduplicate_by_zobrist(records)
    total_needed = train_size + val_size + test_size
    if len(unique_records) < total_needed:
        raise ValueError(
            f"Not enough unique puzzles ({len(unique_records)}) to satisfy requested "
            f"splits (train={train_size}, val={val_size}, test={test_size})."
        )

    rng = random.Random(seed)
    by_band: dict[str, list[PuzzleRecord]] = defaultdict(list)
    for record in unique_records:
        by_band[record.elo_band].append(record)

    for band_records in by_band.values():
        band_records.sort(key=lambda r: r.puzzle_id)
        rng.shuffle(band_records)

    splits: dict[str, list[PuzzleRecord]] = {"test": [], "val": [], "train": []}
    for split_name, target in (("test", test_size), ("val", val_size), ("train", train_size)):
        available = {band: len(items) for band, items in by_band.items()}
        quotas = _allocate_band_quotas(target, available)
        for band, count in quotas.items():
            splits[split_name].extend(by_band[band][:count])
            del by_band[band][:count]
        rng.shuffle(splits[split_name])

    verify_no_zobrist_leakage(splits)
    return splits


def iter_lichess_rows(input_path: Path) -> Iterator[dict[str, str]]:
    """Stream CSV rows from either a plain `.csv` or compressed `.csv.zst` file."""
    if input_path.suffix == ".zst":
        try:
            from compression import zstd as stdlib_zstd
        except ImportError:
            stdlib_zstd = None

        if stdlib_zstd is not None:
            with stdlib_zstd.open(input_path, mode="rt", encoding="utf-8", newline="") as fh:
                yield from csv.DictReader(fh)
            return

        try:
            import zstandard as zstd
        except ImportError as exc:
            raise ImportError(
                "Reading .zst files on Python <3.14 requires the optional 'data' extra: "
                "pip install -e '.[data]'"
            ) from exc

        with input_path.open("rb") as fh:
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(fh) as reader:
                text_stream = io.TextIOWrapper(reader, encoding="utf-8", newline="")
                yield from csv.DictReader(text_stream)
    else:
        with input_path.open("r", encoding="utf-8", newline="") as fh:
            yield from csv.DictReader(fh)


def write_jsonl(path: Path, records: Sequence[PuzzleRecord]) -> str:
    """Write PuzzleRecords to JSONL and return the SHA-256 hex digest of the file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    hasher = hashlib.sha256()
    with path.open("wb") as fh:
        for record in records:
            line = (record.model_dump_json() + "\n").encode("utf-8")
            fh.write(line)
            hasher.update(line)
    return hasher.hexdigest()


def build_dataset_from_file(
    input_path: Path,
    output_dir: Path,
    config_path: Path,
    *,
    max_scan_rows: int | None = None,
) -> dict[str, object]:
    """End-to-end dataset builder controlled by YAML config, writing JSONL + manifest."""
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    source_cfg = cfg["source"]
    split_cfg = cfg["splits"]
    seed = int(cfg["seed"])

    elo_bands = tuple(
        EloBand(b["name"], int(b["min_rating"]), int(b["max_rating"])) for b in cfg["elo_bands"]
    )

    total_needed = int(split_cfg["train"]) + int(split_cfg["val"]) + int(split_cfg["test"])
    per_band_cap = max(total_needed // max(1, len(elo_bands)) * 2, 1000)

    collected_by_band: dict[str, list[PuzzleRecord]] = defaultdict(list)
    seen_zobrist: set[str] = set()

    for idx, row in enumerate(iter_lichess_rows(input_path)):
        if max_scan_rows is not None and idx >= max_scan_rows:
            break
        record = parse_lichess_row(
            row,
            min_popularity=int(source_cfg["min_popularity"]),
            min_nb_plays=int(source_cfg["min_nb_plays"]),
            elo_bands=elo_bands,
        )
        if record is None or record.zobrist_hash in seen_zobrist:
            continue
        if len(collected_by_band[record.elo_band]) >= per_band_cap:
            continue
        seen_zobrist.add(record.zobrist_hash)
        collected_by_band[record.elo_band].append(record)

        if all(len(collected_by_band[b.name]) >= per_band_cap for b in elo_bands):
            break

    all_records = [rec for recs in collected_by_band.values() for rec in recs]
    splits = stratified_split(
        all_records,
        train_size=int(split_cfg["train"]),
        val_size=int(split_cfg["val"]),
        test_size=int(split_cfg["test"]),
        seed=seed,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_splits: dict[str, object] = {}
    for split_name, split_records in splits.items():
        out_path = output_dir / f"{split_name}.jsonl"
        sha256 = write_jsonl(out_path, split_records)
        elo_counts = dict(sorted(Counter(r.elo_band for r in split_records).items()))
        manifest_splits[split_name] = {
            "path": str(out_path),
            "count": len(split_records),
            "sha256": sha256,
            "elo_distribution": elo_counts,
        }

    manifest: dict[str, object] = {
        "seed": seed,
        "config_path": str(config_path),
        "input_path": str(input_path),
        "splits": manifest_splits,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def download_lichess_puzzles(
    url: str,
    destination: Path,
    *,
    chunk_size: int = 1024 * 1024,
    force: bool = False,
) -> Path:
    """Download the Lichess puzzle archive atomically with local file caching."""
    if destination.exists() and not force:
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_name(f"{destination.name}.part")
    req = urllib_request.Request(
        url,
        headers={"User-Agent": "zugzwang-dataset-builder/0.1"},
    )

    downloaded = 0
    next_log_mb = 25
    try:
        with urllib_request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as out:
            total_header = resp.headers.get("Content-Length")
            total_mb = int(total_header) / (1024 * 1024) if total_header else None
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                dl_mb = downloaded / (1024 * 1024)
                if dl_mb >= next_log_mb:
                    if total_mb is not None:
                        print(f"Downloaded {dl_mb:.1f} / {total_mb:.1f} MB...", flush=True)
                    else:
                        print(f"Downloaded {dl_mb:.1f} MB...", flush=True)
                    next_log_mb += 25
        tmp_path.replace(destination)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description="Build stratified Zugzwang puzzle splits.")
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to local Lichess .csv/.csv.zst (if omitted, downloads from configs/data.yaml).",
    )
    parser.add_argument(
        "--raw-path",
        type=Path,
        default=Path("data/raw/lichess_db_puzzle.csv.zst"),
        help="Cache destination used when downloading automatically.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download Lichess archive even if --raw-path already exists.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument("--max-scan-rows", type=int, default=None)
    args = parser.parse_args()

    input_path = args.input
    if input_path is None:
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        url = cfg["source"]["lichess_url"]
        input_path = download_lichess_puzzles(
            url,
            args.raw_path,
            force=args.force_download,
        )

    manifest = build_dataset_from_file(
        input_path=input_path,
        output_dir=args.output_dir,
        config_path=args.config,
        max_scan_rows=args.max_scan_rows,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
