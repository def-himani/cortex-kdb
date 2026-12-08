"""Run the project CLI on a capped paid OpenRouter key and the existing local lake."""
import getpass
import json
import math
import os
from pathlib import Path
import sys
from urllib.error import URLError
from urllib.request import Request, urlopen

from kdbagent.cli import main


def check_budget(data):
    limit = data.get("limit")
    if type(limit) not in (int, float) or not math.isfinite(limit) or not 0 < limit:
        raise ValueError("Set a positive finite OpenRouter key credit limit before running.")
    if data.get("limit_reset") is not None:
        raise ValueError("Choose a non-resetting key credit limit.")
    remaining = data.get("limit_remaining")
    if type(remaining) not in (int, float) or not math.isfinite(remaining) or remaining <= 0:
        raise ValueError("The key has no verified remaining budget.")
    return remaining


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        sys.exit("Usage: uv run python scripts/openrouter.py ingest-library | ingest PDF | ask QUESTION")
    key = os.environ.get("OPENROUTER_API_KEY") or getpass.getpass("Paste your capped OpenRouter key: ").strip()
    request = Request("https://openrouter.ai/api/v1/key", headers={"Authorization": f"Bearer {key}"})
    try:
        with urlopen(request, timeout=20) as response:
            remaining = check_budget(json.load(response)["data"])
    except (URLError, ValueError, KeyError, TimeoutError) as error:
        sys.exit(f"OpenRouter key check failed: {error}")
    os.environ["OPENROUTER_API_KEY"] = key
    os.environ.setdefault("CORTEX_CHUNK_CACHE", "1")
    os.environ.setdefault("CORTEX_RECOVER_PARTIAL", "1")
    if args[0] == "ingest-library" and "--pages-per-chunk" not in args:
        args.extend(["--pages-per-chunk", "2"])
    print(f"OpenRouter key budget remaining: ${remaining:.3f}", flush=True)
    profile = Path(__file__).resolve().parents[1] / "models" / "openrouter.toml"
    sys.exit(main(["--model-config", str(profile), *args]))
