"""Run the project CLI with a capped paid OpenRouter key."""
import getpass
import os
import sys
from pathlib import Path
from kdbagent.cli import main

if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        raise SystemExit("Usage: uv run python scripts/openrouter.py ingest-library | ingest PDF | ask QUESTION")
    key = os.environ.get("OPENROUTER_API_KEY") or getpass.getpass("Paste your capped OpenRouter key: ").strip()
    if not key:
        raise SystemExit("An OpenRouter API key is required.")
    os.environ["OPENROUTER_API_KEY"] = key
    os.environ.setdefault("CORTEX_CHUNK_CACHE", "1")
    os.environ.setdefault("CORTEX_RECOVER_PARTIAL", "1")
    profile = Path(__file__).resolve().parents[1] / "models" / "openrouter.toml"
    raise SystemExit(main(["--model-config", str(profile), *args]))
