"""Local, content-addressed cache for validated extraction chunks."""

from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


USAGE_KEYS = ("input_tokens", "output_tokens", "requests", "tool_calls", "cache_read_tokens")


def digest(value) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, default=str)
    return sha256(encoded.encode("utf-8")).hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            json.dump(payload, file, indent=2, ensure_ascii=False, allow_nan=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class ChunkCache:
    def __init__(self, directory: Path, identity: dict):
        self.directory = Path(directory)
        self.identity = identity

    def path(self, pdf_sha256: str, pages: list[int], prompt: str) -> Path:
        key = digest({"identity": self.identity, "pdf": pdf_sha256,
                      "pages": pages, "prompt": prompt})
        page_label = "-".join(str(page) for page in pages)
        return self.directory / pdf_sha256 / f"pages-{page_label}-{key}.json"

    def load(self, path: Path) -> dict | None:
        if not path.exists():
            return None
        entry = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(entry, dict) or entry.get("key") != path.stem:
            raise ValueError("Cache entry identity mismatch")
        output, usage = entry.get("output"), entry.get("usage")
        if not isinstance(output, dict) or not isinstance(usage, dict):
            raise ValueError("Malformed cached output or usage")
        if any(type(usage.get(key)) is not int or usage[key] < 0 for key in USAGE_KEYS):
            raise ValueError("Malformed cached usage")
        payload = {"output": output, "usage": usage}
        if "recovery" in entry:
            if not isinstance(entry["recovery"], dict) or entry["recovery"].get("partial") is not True:
                raise ValueError("Malformed recovery metadata")
            payload["recovery"] = entry["recovery"]
        if entry.get("digest") != digest(payload):
            raise ValueError("Cache entry content mismatch")
        return entry

    def save(self, path: Path, output: dict, usage: dict, *, recovery: dict | None = None) -> None:
        payload = {"output": output, "usage": usage}
        if recovery is not None:
            payload["recovery"] = recovery
        atomic_json(path, {"key": path.stem, **payload, "digest": digest(payload)})

    def failure(self, path: Path, payload: dict) -> Path:
        destination = path.with_suffix(".failed.json")
        atomic_json(destination, payload)
        return destination
