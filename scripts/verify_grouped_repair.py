"""Read-only preflight for the two interrupted OpenRouter papers.

No inference, no lake connection, no cache or checkpoint writes.
"""
import os
from pathlib import Path

from kdb_tools import config
from kdb_tools.media import sha256_of

from kdbagent import ingest
from kdbagent.chunking import iter_pdf_chunks


def main():
    root = Path("kdb").resolve()
    # Client construction needs a nonempty key, but this preflight never calls it.
    os.environ.setdefault("OPENROUTER_API_KEY", "offline-preflight-only")
    cfg = config.load(Path("models/openrouter.toml"))
    agent = ingest.make_agent(config.model_from(cfg), root, config.settings_from(cfg))
    cache = ingest.make_chunk_cache(root, agent, cfg.model, cfg.context)
    ok = True
    for paper, prefix in [("2306.03310", 6), ("2307.15818", 22)]:
        pdf = root / "papers" / f"{paper}.pdf"
        digest = sha256_of(pdf.read_bytes())
        found = set()
        for chunk, prompt in iter_pdf_chunks(pdf, ingest.get_prompt_budget(cfg.context), pages_per_chunk=1):
            if min(chunk.pages) > prefix:
                break
            try:
                result = ingest.load_validated_chunk(chunk, prompt, pdf_sha256=digest, cache=cache)
            except (ValueError, OSError) as error:
                print(f"{paper} pages {chunk.pages}: INVALID: {error}", flush=True)
                ok = False
                continue
            if result is None:
                print(f"{paper} pages {chunk.pages}: CACHE MISS", flush=True)
                ok = False
            else:
                found.update(chunk.pages)
                print(f"{paper} pages {chunk.pages}: CACHE REUSED", flush=True)
        if found != set(range(1, prefix + 1)):
            ok = False
        print(f"{paper}: {len(found)}/{prefix} previous pages reusable", flush=True)
    print("New model requests: 0")
    print("Cache preflight:", "PASSED" if ok else "FAILED; do not run paid ingestion")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
