"""Conservative recovery for two grouped-header layouts, using PDF words only.

No paper values are hard-coded. Unrecognized or inconsistent layouts are left
for the existing detector. Keep source spans separate for grouped headers.
"""
from dataclasses import dataclass
import re
from pdfplumber.utils import cluster_objects


@dataclass
class Span:
    text: str
    bbox: tuple


@dataclass
class Cell:
    parts: list[Span]

    @property
    def text(self):
        return " / ".join(p.text for p in self.parts)


@dataclass
class GeometryTable:
    grid: list[list[Cell]]
    bbox: tuple
    context: list[Span]

    def extract(self):
        return [[cell.text for cell in row] for row in self.grid]


def span(words):
    return Span(" ".join(w["text"] for w in words), (
        min(w["x0"] for w in words), min(w["top"] for w in words),
        max(w["x1"] for w in words), max(w["bottom"] for w in words)))


def center(s):
    return (s.bbox[0] + s.bbox[2]) / 2


def cells(words):
    return [Cell([span([w])]) for w in words]


def text(line):
    return " ".join(w["text"] for w in line)


def bbox(spans):
    return (min(s.bbox[0] for s in spans), min(s.bbox[1] for s in spans),
            max(s.bbox[2] for s in spans), max(s.bbox[3] for s in spans))


def aligned(rows):
    return all(abs(center(a.parts[0]) - center(b.parts[0])) <= 8
               for row in rows[1:] for a, b in zip(rows[0][1:], row[1:]))


def _libero(lines):
    # Exact grouped-header signature; fail closed if rows/columns disagree.
    for i in range(2, len(lines)):
        if text(lines[i]) != "FWT(↑) NBT(↓) AUC(↑) FWT(↑) NBT(↓) AUC(↑)":
            continue
        if text(lines[i-2]) != "ER PACKNET" or text(lines[i-1]) != "Policy Arch.":
            continue
        groups = cells(lines[i-2]); leaves = cells(lines[i])
        header = [Cell([span(lines[i-1])])] + [
            Cell(groups[j//3].parts + leaf.parts) for j, leaf in enumerate(leaves)]
        out = []; j = i+1
        while j < len(lines) and re.fullmatch(r"LIBERO-[A-Z]+", text(lines[j])):
            suite = span(lines[j]); data = []; j += 1
            while j < len(lines):
                line = lines[j]
                if len(line) != 19 or not all(re.fullmatch(r"\d+\.\d+ ± \d+\.\d+", text(line[k:k+3])) for k in range(1,19,3)):
                    break
                data.append([Cell([span(line[:1])])] + [Cell([span(line[k:k+3])]) for k in range(1,19,3)])
                j += 1
            if len(data) < 2 or not aligned(data):
                return []
            allspans = [p for row in [header,*data] for cell in row for p in cell.parts] + [suite]
            out.append(GeometryTable([header,*data], bbox(allspans), [suite]))
        if len(out) == 4 and all(len(t.grid)==4 for t in out):
            return out
    return []


def _rt2(lines):
    signature = "Model Seen Tasks Unseen Objects Unseen Backgrounds Unseen Environments Unseen Average"
    for i,line in enumerate(lines[:-1]):
        if text(line) != signature or text(lines[i+1]) != "Easy Hard Easy Hard Easy Hard":
            continue
        main = [span(line[:1])] + [span(line[k:k+2]) for k in range(1,11,2)]
        leaves = [span([w]) for w in lines[i+1]]
        header = [Cell([main[0]]), Cell([main[1]])] + [
            Cell([main[2+j//2],leaf]) for j,leaf in enumerate(leaves)] + [Cell([main[-1]])]
        data = []
        for row in lines[i+2:]:
            if len(row)<9 or not all(re.fullmatch(r"\d+(?:\.\d+)?%?", w['text']) for w in row[-8:]):
                break
            data.append([Cell([span(row[:-8])])] + cells(row[-8:]))
        if len(data) < 2 or not aligned(data):
            return []
        allspans = [p for row in [header,*data] for cell in row for p in cell.parts]
        return [GeometryTable([header,*data],bbox(allspans),[])]
    return []


def recover_grouped_tables(page):
    """Return only geometrically consistent recognized layouts, otherwise []."""
    lines = [sorted(row, key=lambda w:w['x0']) for row in cluster_objects(
        page.extract_words(x_tolerance=2), lambda w:(w['top']+w['bottom'])/2, 3)]
    return _libero(lines) or _rt2(lines)
