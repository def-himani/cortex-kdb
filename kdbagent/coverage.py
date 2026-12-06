"""Read paper-level coverage and review items without opening the live lake."""
from collections import Counter
import json


def review_pages(report):
    kinds = {"training", "dataset", "result", "table_result", "model"}
    pages = {item["page"] for item in report.get("skipped", [])
             if item.get("kind") in kinds and isinstance(item.get("page"), int)}
    for chunk in report.get("chunks", []):
        if chunk.get("recovery") or chunk.get("possible_truncation"):
            pages.update(chunk["pages"])
    return pages


def show_coverage(path, paper=None):
    state = json.loads(path.read_text())
    if paper and paper not in state["papers"]:
        raise ValueError(f"No checkpoint entry for {paper}")
    print("Paper        State         Training links  Results  Skips  Pages for review")
    for pid, record in state["papers"].items():
        if paper and paper != pid:
            continue
        report = record.get("report", {})
        tables = Counter(ref.partition("/")[0] for ref in set(report.get("touched_rows", [])))
        skipped = report.get("skipped", [])
        pages = ", ".join(map(str, sorted(review_pages(report)))) or "—"
        print(f"{pid:12} {record['status']:12} {tables['trained_on']:14} {tables['results']:8} {len(skipped):6}  {pages}")
        if paper:
            for item in skipped:
                print(f"  p.{item.get('page')} {item.get('kind')} {item.get('entity')}: {item.get('reason')}")
            if record.get("review"):
                print("Latest targeted review:", record["review"])
