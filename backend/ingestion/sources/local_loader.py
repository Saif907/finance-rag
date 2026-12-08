from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from ingestion.schemas import FilingMetadata
from ingestion.sources.metadata_extractor import build_soup, extract_filing_metadata

_HTML_SUFFIXES = frozenset({".htm", ".html"})
_META_CHARSET_RE = re.compile(r"charset=([A-Za-z0-9_-]+)", re.IGNORECASE)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


@dataclass(frozen=True, slots=True)
class LoadedFiling:
    """Decoded local SEC filing ready for layout-aware parsing."""

    file_path: Path
    html_text: str
    metadata: FilingMetadata


def compute_file_sha256(file_path: Path, chunk_size: int = 65_536) -> str:
    """Compute SHA-256 hex digest using bounded memory streaming."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        while block := handle.read(chunk_size):
            hasher.update(block)
    return hasher.hexdigest()


def decode_html_bytes(raw_bytes: bytes) -> str:
    """Decode SEC filing bytes safely without emitting C1 control characters."""
    try:
        return _CONTROL_CHARS_RE.sub("", raw_bytes.decode("utf-8-sig"))
    except UnicodeDecodeError:
        pass

    head = raw_bytes[:4096].decode("ascii", errors="ignore")
    charset_match = _META_CHARSET_RE.search(head)
    declared = charset_match.group(1).lower() if charset_match else ""

    if declared in {"windows-1252", "cp1252", "iso-8859-1", "latin1", "latin-1"}:
        candidates = ["cp1252", "utf-8-sig"]
    elif declared in {"utf-8", "utf8"}:
        candidates = ["utf-8-sig", "cp1252"]
    else:
        candidates = ["cp1252", "utf-8-sig"]

    for encoding in candidates:
        try:
            return _CONTROL_CHARS_RE.sub("", raw_bytes.decode(encoding))
        except (LookupError, UnicodeDecodeError):
            continue

    fallback = "utf-8-sig" if declared in {"utf-8", "utf8"} else "cp1252"
    return _CONTROL_CHARS_RE.sub("", raw_bytes.decode(fallback, errors="replace"))


def is_filing_html_path(path: Path) -> bool:
    """Return True if path is an SEC filing HTML file and not a saved browser asset."""
    if not path.is_file() or path.suffix.lower() not in _HTML_SUFFIXES:
        return False

    for part in path.parts[:-1]:
        lowered = part.lower()
        if lowered.endswith("_files") or lowered.startswith(".") or lowered == "__pycache__":
            return False
    return True


def discover_filing_paths(
    data_dir: Path,
    tickers: set[str] | None = None,
) -> list[Path]:
    """Deterministically discover all SEC HTML filing paths under data_dir."""
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Data directory does not exist: '{root}'.")

    normalized_tickers = {t.strip().upper() for t in tickers} if tickers else None
    paths: list[Path] = []

    for candidate in root.rglob("*"):
        if not is_filing_html_path(candidate):
            continue
        if normalized_tickers is not None:
            parent_ticker = candidate.parent.name.upper()
            if parent_ticker not in normalized_tickers:
                continue
        paths.append(candidate)

    return sorted(paths)


def load_local_filing(
    file_path: Path,
    parse_dom: bool = True,
) -> LoadedFiling:
    """Read, decode, hash, and extract FilingMetadata for one local SEC HTML file."""
    resolved = Path(file_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Filing file not found: '{resolved}'.")

    raw_bytes = resolved.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    html_text = decode_html_bytes(raw_bytes)
    soup = build_soup(html_text) if parse_dom else None
    metadata = extract_filing_metadata(
        html_text=html_text,
        source_path=resolved,
        sha256=sha256,
        soup=soup,
    )
    return LoadedFiling(file_path=resolved, html_text=html_text, metadata=metadata)


def iter_local_filings(
    data_dir: Path,
    tickers: set[str] | None = None,
) -> Iterator[LoadedFiling]:
    """Yield LoadedFiling objects lazily across all discovered filings in data_dir."""
    for path in discover_filing_paths(data_dir=data_dir, tickers=tickers):
        yield load_local_filing(path)
