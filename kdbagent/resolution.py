"""Ontology term resolution and stable entity identification."""

import unicodedata
import re
from collections import defaultdict
from urllib.parse import quote
from pathlib import PurePosixPath
import posixpath

from kdb_tools import bundle


ROBOTICS = "https://kdb.aegean.ai/robotics/"
DATASETS = "https://kdb.aegean.ai/datasets/"
VLA_DATASETS = "https://kdb.aegean.ai/vla-datasets/"
VLA_CLASSES = "https://kdb.aegean.ai/vla/classes/"


class ResolutionError(ValueError):
    """An entity or ontology term cannot be resolved safely."""


def normalize_name(value: str) -> str:
    """Normalize names without discarding meaningful punctuation."""
    value = unicodedata.normalize("NFKC", value)
    return " ".join(value.split()).casefold()


def entity_iri(iri_base: str, table: str, name: str) -> str:
    """Generate a stable team-specific entity IRI."""
    normalized = normalize_name(name)
    if not normalized:
        raise ResolutionError("Entity name cannot be empty")
    identifier = quote(normalized, safe="-._")
    return f"{iri_base}{table}/{identifier}"


class TermResolver:
    """Resolve names and aliases against ontology terms and their extensions."""

    def __init__(self, root):
        self.index = defaultdict(set)
        self.terms = set()
        self.term_labels = {}
        self.term_sources = defaultdict(list)
        self.term_scopes = {}
        self.term_broader = defaultdict(set)
        self.ontology_bases = {}
        self.ontology_parents = defaultdict(set)
        pages = list(bundle.load(root).concepts)
        paths = {}
        for page in pages:
            path = str(page.rel).lstrip("/")
            paths[path] = page
        for path, page in paths.items():
            metadata = page.frontmatter or {}
            parts = PurePosixPath(path).parts
            if metadata.get("type") != "Ontology" or len(parts) < 3 or parts[0] != "ontology":
                continue
            domain = parts[1]
            base_iri = metadata.get("base_iri")
            if isinstance(base_iri, str):
                self.ontology_bases[domain] = base_iri
            for parent in metadata.get("extends", []):
                if not isinstance(parent, str):
                    continue
                parent_path = (parent.lstrip("/") if parent.startswith("/")
                               else posixpath.join(posixpath.dirname(path), parent))
                parent_parts = PurePosixPath(posixpath.normpath(parent_path)).parts
                if len(parent_parts) >= 3 and parent_parts[0] == "ontology":
                    self.ontology_parents[domain].add(parent_parts[1])

        for page in pages:
            metadata = page.frontmatter or {}
            if metadata.get("type") != "Term":
                continue
            iri = metadata.get("iri")
            if not isinstance(iri, str):
                continue
            self.terms.add(iri)
            label = metadata.get("pref_label") or metadata.get("title") or iri.rsplit("/", 1)[-1]
            self.term_labels[iri] = label
            path = str(page.rel).lstrip("/")
            parts = PurePosixPath(path).parts
            if len(parts) >= 4 and parts[0] == "ontology":
                self.term_scopes[iri] = (parts[1], parts[2])
            labels = [metadata.get("pref_label"), metadata.get("title"),
                      iri.rsplit("/", 1)[-1], *metadata.get("alt_labels", [])]
            for label in labels:
                if isinstance(label, str):
                    self.index[normalize_name(label)].add(iri)
            sources = metadata.get("sources", [])
            if isinstance(sources, list):
                self.term_sources[iri].extend(
                    source for source in sources if isinstance(source, dict)
                )
            for parent in metadata.get("broader", []):
                if not isinstance(parent, str):
                    continue
                if parent.startswith(("https://", "http://")):
                    self.term_broader[iri].add(parent)
                else:
                    parent_path = (parent.lstrip("/") if parent.startswith("/")
                                   else posixpath.join(posixpath.dirname(path), parent))
                    target = paths.get(posixpath.normpath(parent_path))
                    target_iri = (target.frontmatter or {}).get("iri") if target else None
                    if isinstance(target_iri, str):
                        self.term_broader[iri].add(target_iri)

    def prompt_vocabulary(self) -> str:
        """List canonical labels by ontology category for extraction."""
        grouped = defaultdict(set)
        for iri, (_, category) in self.term_scopes.items():
            if category in {"tasks", "benchmarks", "embodiments", "perturbations",
                            "models", "collection", "roles", "modalities"}:
                grouped[category].add(self.label(iri))
        return "\n".join(f"{category}: {', '.join(sorted(labels))}"
                         for category, labels in sorted(grouped.items()))

    def label(self, iri: str) -> str:
        """Return the preferred label for a known term."""
        return self.term_labels.get(iri, iri.rsplit("/", 1)[-1])

    def match_terms(self, text: str, *prefixes: str) -> set[str]:
        """Find ontology terms whose preferred or alternative labels occur in text."""
        normalized = normalize_name(text)
        matches = set()
        for label, iris in self.index.items():
            if not label or not re.search(
                r"(?<![\w-])" + re.escape(label) + r"(?![\w-])",
                normalized,
                re.I,
            ):
                continue
            matches.update(
                iri for iri in iris if self._in_scope(iri, prefixes)
            )
        return matches

    def sources_for_paper(self, paper_id: str, *prefixes: str) -> dict[str, list[dict]]:
        """Return cited term evidence whose resource is this paper."""
        found = {}
        for iri, sources in self.term_sources.items():
            if prefixes and not self._in_scope(iri, prefixes):
                continue
            matching = [
                source for source in sources
                if isinstance(source.get("resource"), str)
                and PurePosixPath(source["resource"]).stem == paper_id
            ]
            if matching:
                found[iri] = matching
        return found

    def closest_broader(self, iri: str, *prefixes: str) -> set[str]:
        """Return nearest broader terms within the requested ontology scope."""
        distances = {}
        pending = [(parent, 1) for parent in self.term_broader.get(iri, ())]
        while pending:
            current, distance = pending.pop()
            if current in distances and distances[current] <= distance:
                continue
            distances[current] = distance
            pending.extend(
                (parent, distance + 1)
                for parent in self.term_broader.get(current, ())
            )
        scoped = {
            iri: distance
            for iri, distance in distances.items()
            if self._in_scope(iri, prefixes)
        }
        if not scoped:
            return set()
        nearest = min(scoped.values())
        return {iri for iri, distance in scoped.items() if distance == nearest}

    def _in_scope(self, iri: str, prefixes: tuple[str, ...]) -> bool:
        if not prefixes:
            return True
        if any(iri.startswith(prefix) for prefix in prefixes):
            return True
        scope = getattr(self, "term_scopes", {}).get(iri)
        if scope is None:
            return False
        term_domain, term_kind = scope
        for prefix in prefixes:
            for domain, base_iri in getattr(self, "ontology_bases", {}).items():
                if not prefix.startswith(base_iri):
                    continue
                requested_kind = prefix[len(base_iri):].strip("/").split("/", 1)[0]
                if requested_kind and requested_kind != term_kind:
                    continue
                pending, visited = [term_domain], set()
                while pending:
                    current = pending.pop()
                    if current in visited:
                        continue
                    visited.add(current)
                    if current == domain:
                        return True
                    pending.extend(getattr(self, "ontology_parents", {}).get(current, ()))
        return False

    def within(self, *prefixes: str) -> set[str]:
        """Return terms in a requested ontology family, including its extensions."""
        return {
            iri for iri in self.terms
            if self._in_scope(iri, prefixes)
        }

    def is_narrower(self, iri: str, ancestor: str) -> bool:
        """Whether a term is a strict descendant of another term via ``broader``."""
        pending = list(getattr(self, "term_broader", {}).get(iri, ()))
        visited = set()
        while pending:
            current = pending.pop()
            if current == ancestor:
                return True
            if current not in visited:
                visited.add(current)
                pending.extend(getattr(self, "term_broader", {}).get(current, ()))
        return False

    def _label_candidates(self, name: str) -> set[str]:
        if name in self.terms:
            return {name}
        candidates = set(self.index.get(normalize_name(name), set()))
        if not candidates and not name.startswith(("http://", "https://")):
            wanted = re.sub(r"[\s_‐‑–—-]+", " ", normalize_name(name))
            candidates = {
                iri for label, iris in self.index.items()
                if re.sub(r"[\s_‐‑–—-]+", " ", label) == wanted
                for iri in iris
            }
        return candidates

    def resolve(self, name: str | None, *prefixes: str) -> str | None:
        """Resolve a term within the expected ontology category."""
        if name is None or not name.strip():
            return None
        candidates = {
            iri for iri in self._label_candidates(name)
            if self._in_scope(iri, prefixes)
        }
        if len(candidates) == 1:
            return next(iter(candidates))
        if not candidates:
            raise ResolutionError(f"Unknown ontology term: {name!r}")
        raise ResolutionError(f"Ambiguous ontology term: {name!r}")

    def resolve_suite(self, name: str | None, benchmark: str, *prefixes: str) -> str | None:
        """Resolve a table header only to a suite narrower than its benchmark."""
        if name is None or not name.strip():
            return None
        candidates = {
            iri for iri in self._label_candidates(name)
            if self._in_scope(iri, prefixes) and self.is_narrower(iri, benchmark)
        }
        if len(candidates) == 1:
            return next(iter(candidates))
        if not candidates:
            return None
        raise ResolutionError(f"Ambiguous suite term: {name!r}")

    def mentions(self, name: str, text: str, *prefixes: str) -> bool:
        """Check whether source text contains the resolved label or a verified alias."""
        iri = self.resolve(name, *prefixes)
        if iri is None:
            return False
        text = normalize_name(text)
        return any(
            iri in iris
            and re.search(r"(?<![\w-])" + re.escape(label) + r"(?![\w-])", text, re.I)
            for label, iris in self.index.items()
        )


class EntityResolver:
    """Reuse existing model and dataset rows by title or alias."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.index = defaultdict(set)
        for table in ("models", "datasets"):
            rows = ctx.lake.con.execute(f"SELECT iri, title, aliases FROM {table}").fetchall()
            for iri, title, aliases in rows:
                self.remember(table, title, iri)
                for alias in aliases or []:
                    self.remember(table, alias, iri)

    def remember(self, table: str, name: str, iri: str) -> None:
        self.index[(table, normalize_name(name))].add(iri)

    def resolve(self, table: str, name: str) -> str:
        if table not in ("models", "datasets"):
            raise ResolutionError(f"Unsupported entity table: {table}")
        key = (table, normalize_name(name))
        matches = self.index.get(key, set())
        if len(matches) > 1:
            raise ResolutionError(f"Ambiguous {table} entity: {name!r}")
        if matches:
            return next(iter(matches))
        iri = entity_iri(self.ctx.iri_base, table, name)
        self.remember(table, name, iri)
        return iri


class OntologySearch:
    """Read-only term index with reverse traversal of broader links."""

    def __init__(self, root):
        self.records = {}
        self.children = defaultdict(set)
        paths = {}
        pending = []
        for page in bundle.load(root).concepts:
            fm = page.frontmatter or {}
            iri = fm.get("iri")
            if fm.get("type") != "Term" or not isinstance(iri, str):
                continue
            path = str(page.rel).lstrip("/")
            labels = [x for x in fm.get("alt_labels", []) if isinstance(x, str)]
            category = PurePosixPath(path).parent.name
            self.records[iri] = {
                "iri": iri,
                "label": fm.get("pref_label") or fm.get("title") or iri.rsplit("/", 1)[-1],
                "aliases": labels,
                "category": category,
            }
            paths[path] = iri
            pending.append((iri, path, fm.get("broader") or []))

        for child, path, parents in pending:
            for parent in parents:
                if not isinstance(parent, str):
                    continue
                if parent in self.records:
                    target = parent
                else:
                    rel = parent.lstrip("/") if parent.startswith("/") else posixpath.join(posixpath.dirname(path), parent)
                    target = paths.get(posixpath.normpath(rel))
                if target is not None:
                    self.children[target].add(child)

    def narrower(self, iri: str, include_self: bool = True) -> list[str]:
        """Return transitive descendants, handling cycles and multiple parents."""
        if iri not in self.records:
            raise ResolutionError(f"Unknown ontology term: {iri!r}")
        seen = set()
        stack = [iri]
        while stack:
            current = stack.pop()
            if current not in seen:
                seen.add(current)
                stack.extend(self.children[current] - seen)
        if not include_self:
            seen.discard(iri)
        return sorted(seen)

    @staticmethod
    def _names(record: dict) -> list[str]:
        return [record["label"], *record["aliases"], record["iri"].rsplit("/", 1)[-1]]

    def match(self, name: str, *prefixes: str) -> str:
        """Require an unambiguous label, alias or IRI in the requested category."""
        wanted = normalize_name(name)
        matches = [iri for iri, row in self.records.items()
                   if (not prefixes or any(iri.startswith(p) for p in prefixes))
                   and (iri == name or wanted in {normalize_name(x) for x in self._names(row)})]
        if len(matches) != 1:
            status = "Unknown" if not matches else "Ambiguous"
            raise ResolutionError(f"{status} ontology term: {name!r}; search_terms for the exact IRI")
        return matches[0]

    def search(self, query: str, category: str | None = None) -> list[dict]:
        """Search names, not raw paper text; prefer exact matches."""
        wanted = normalize_name(query)
        found = []
        for iri, row in self.records.items():
            if category and row["category"] != category:
                continue
            names = [normalize_name(x) for x in self._names(row)]
            exact = iri == query or wanted in names
            if exact or not wanted or any(wanted in x for x in names):
                found.append((not exact, iri, row))
        return [row for _, _, row in sorted(found, key=lambda item: item[:2])]
