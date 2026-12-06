"""Conservative name expansion from grounded, explicit acronym definitions."""
import re
import unicodedata


def name_key(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).split()).casefold()


def acronym_aliases(name: str, quote: str) -> list[str]:
    """Find a full name / acronym pair explicitly present in a quotation.

    Require matching initials and an exact entity-name match. Do not infer
    acronyms from arbitrary names or strip punctuation from model variants.
    Caller must ground the quotation before using these aliases.
    """
    found = []
    text = " ".join(quote.split())
    # The model sometimes gives an explicit compound-word expansion whose
    # initials cannot be recovered mechanically (e.g. MultiContext -> MC).
    # Accept only the exact full parenthetical name when present in evidence.
    supplied = re.fullmatch(r"(.+?)\s+\(([A-Z][A-Z0-9]{1,9})\)", " ".join(name.split()))
    if supplied and re.search(r"(?<!\w)" + re.escape(name_key(name)) + r"(?!\w)", name_key(text)):
        long, short = supplied.groups()
        letters = iter(re.sub(r"[^A-Za-z0-9]", "", long).upper())
        if (len(long.split()) >= 2 and long[0].upper() == short[0]
                and all(any(letter == initial for letter in letters) for initial in short)):
            found.extend([long, short])
    for match in re.finditer(r"\(([A-Z][A-Z0-9]{1,9})\)", text):
        short = match.group(1)
        # Restrict to contiguous alphabetic words before the parentheses.
        preceding = text[:match.start()].rstrip()
        suffix = re.search(r"[A-Za-z]+(?:[ -][A-Za-z]+)*$", preceding)
        if suffix is None:
            continue
        words = list(re.finditer(r"[A-Za-z]+", suffix.group()))
        if len(words) < len(short):
            continue
        last = words[-len(short):]
        if "".join(word.group()[0].upper() for word in last) != short:
            continue
        long = suffix.group()[last[0].start():]
        full = f"{long} ({short})"
        variants = [long, short, full]
        if name_key(name) in {name_key(item) for item in variants}:
            for item in variants:
                if name_key(item) != name_key(name) and item not in found:
                    found.append(item)
    return found
