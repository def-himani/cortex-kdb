"""Versioned paper library for the Physical AI kDB."""

import json
from pathlib import Path


PAPERS = json.loads(Path(__file__).with_name("papers.json").read_text(encoding="utf-8"))
PAPER_VERSIONS = {pid: entry["version"] for pid, entry in PAPERS.items()}


HELD_OUT_PAPER = "2510.13626"


def paper_origin(arxiv_id: str) -> str:
    """Return the exact versioned arXiv source URL."""

    version = PAPER_VERSIONS[arxiv_id]

    return f"https://arxiv.org/abs/{arxiv_id}{version}"


def submission_one_papers(root: Path) -> list[Path]:
    """Return the 30 initial papers, excluding the held-out paper."""

    return [
        root / "papers" / f"{arxiv_id}.pdf"
        for arxiv_id in sorted(PAPER_VERSIONS)
        if arxiv_id != HELD_OUT_PAPER
    ]


def submission_two_paper(root: Path) -> Path:
    """Return the held-out incremental ingestion paper."""

    return root / "papers" / f"{HELD_OUT_PAPER}.pdf"
