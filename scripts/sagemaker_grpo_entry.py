"""Amazon SageMaker Training Job entrypoint fetching Stockfish 19 and invoking GRPO."""

from __future__ import annotations

import os
import stat
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from zugzwang.eval.reward import resolve_stockfish_path  # noqa: E402
from zugzwang.train.grpo import main  # noqa: E402

STOCKFISH_19_LINUX_URL = (
    "https://github.com/official-stockfish/Stockfish/releases/download/"
    "sf_19/stockfish-linux-x86-64-universal.tar.gz"
)


def _find_extracted_stockfish(root_dir: Path) -> Path | None:
    """Locate the extracted Stockfish executable inside an unpacked release directory."""
    for candidate in sorted(root_dir.rglob("stockfish*")):
        if not candidate.is_file():
            continue
        suffix = candidate.suffix.lower()
        if suffix in {".gz", ".tar", ".md", ".txt", ".pdf", ".sh"}:
            continue
        if candidate.name.startswith("stockfish"):
            return candidate
    return None


def ensure_stockfish_installed(
    install_dir: Path | None = None,
    download_url: str = STOCKFISH_19_LINUX_URL,
) -> str:
    """Ensure Stockfish 19 Linux x86-64 binary is available inside the SageMaker container."""
    found = resolve_stockfish_path("stockfish")
    if found is not None:
        os.environ["STOCKFISH_PATH"] = found
        print(f"Using existing Stockfish binary: {found}", flush=True)
        return found

    target_dir = install_dir or (ROOT / "bin" / "stockfish19")
    target_dir.mkdir(parents=True, exist_ok=True)

    existing = _find_extracted_stockfish(target_dir)
    if existing is None:
        archive_path = target_dir / "stockfish-linux-x86-64-universal.tar.gz"
        print(f"Downloading Stockfish 19 Linux binary from {download_url}...", flush=True)
        req = urllib.request.Request(download_url, headers={"User-Agent": "zugzwang-grpo"})
        with urllib.request.urlopen(req, timeout=120) as resp, archive_path.open("wb") as out:
            out.write(resp.read())
        with tarfile.open(archive_path, "r:gz") as tar:
            tar.extractall(path=target_dir)
        archive_path.unlink(missing_ok=True)
        existing = _find_extracted_stockfish(target_dir)

    if existing is None:
        raise RuntimeError(f"Failed to locate Stockfish binary after extracting into {target_dir}")

    current_mode = existing.stat().st_mode
    existing.chmod(current_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    resolved = str(existing.resolve())
    os.environ["STOCKFISH_PATH"] = resolved
    print(f"Using downloaded Stockfish 19 binary: {resolved}", flush=True)
    return resolved


if __name__ == "__main__":
    ensure_stockfish_installed()
    main()
