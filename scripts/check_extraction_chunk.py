"""Test one PDF page without lake writes; cache its validated output for ingestion."""

import argparse
import json
from pathlib import Path

from kdb_tools import config, guard
from kdb_tools.media import sha256_of

from kdbagent import ingest
from kdbagent.chunking import iter_pdf_chunks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper", help="Unversioned arXiv ID")
    parser.add_argument("page", type=int)
    parser.add_argument("--recover-only", action="store_true", help="salvage a saved failure without model inference")
    args = parser.parse_args()
    root = Path("kdb").resolve()
    pdf = root / "papers" / f"{args.paper}.pdf"
    cfg = config.load(Path("kdb.toml"))
    agent = ingest.make_agent(config.model_from(cfg), root, config.settings_from(cfg))
    cache = ingest.make_chunk_cache(root, agent, cfg.model, cfg.context)
    sha = sha256_of(pdf.read_bytes())
    chunks = iter_pdf_chunks(pdf, ingest.get_prompt_budget(cfg.context), pages_per_chunk=1)
    found = False
    for chunk, prompt in chunks:
        if chunk.pages[0] > args.page:
            break
        if chunk.pages != [args.page]:
            continue
        found = True
        guard.check(prompt, cfg.context)
        print(f"Testing {args.paper}, page {args.page}", flush=True)
        if args.recover_only:
            from kdbagent.recovery import recover_saved_failure
            path = cache.path(sha, list(chunk.pages), prompt)
            entry = cache.load(path)
            if entry is not None:
                print("A cache entry already exists:", path)
                print(json.dumps(entry, indent=2, ensure_ascii=False))
                continue
            recovered = recover_saved_failure(chunk, cache, path)
            if recovered is None:
                failure = path.with_suffix(".failed.json")
                print("No recoverable validated facts in:", failure)
                if failure.is_file():
                    report = json.loads(failure.read_text(encoding="utf-8"))
                    print(json.dumps(report.get("validation_retries", []), indent=2, ensure_ascii=False))
                return 1
            output, usage, metadata = recovered
            print(output.model_dump_json(indent=2))
            print("Partial recovery:", metadata["accepted"], "validated facts")
            print("Prior failed-run observed usage (lower bound):", usage)
            print("New model requests: 0")
            print("Cache:", path)
            continue
        try:
            result = ingest.run_extraction_chunk(agent, chunk, prompt, pdf_sha256=sha, cache=cache, context=cfg.context)
        except Exception as error:
            print(f"FAILED: {type(error).__name__}: {error}")
            failure = cache.path(sha, list(chunk.pages), prompt).with_suffix(".failed.json")
            if failure.exists():
                print("\n--- VALIDATION RETRIES ---")
                report = json.loads(failure.read_text(encoding="utf-8"))
                for retry in report.get("validation_retries", []):
                    print(retry)
                    print("-" * 60)
            return 1
        print(result.output.model_dump_json(indent=2))
        print("Reused cached output:", result.cached)
        if result.recovery:
            print("Partial recovery: review required")
        print("Usage for this invocation:", result.usage)
        print("Cache:", cache.path(sha, list(chunk.pages), prompt))
    if found:
        return 0
    parser.error(f"Page {args.page} is not in the paper")


if __name__ == "__main__":
    raise SystemExit(main())
