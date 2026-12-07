"""Read paper-level coverage and review items without opening the live lake."""
from collections import Counter
import json


def review_pages(report):
    kinds = {"training", "dataset", "result", "table_result", "model"}
    pages = {item["page"] for item in report.get("skipped", [])
             if item.get("kind") in kinds and isinstance(item.get("page"), int)}
    for chunk in report.get("chunks", []):
        if chunk.get("recovery") or chunk.get("failure") or chunk.get("possible_truncation"):
            pages.update(chunk["pages"])
    return pages


def show_coverage(path, paper=None):
    state = json.loads(path.read_text())
    if paper and paper not in state["papers"]:
        raise ValueError(f"No checkpoint entry for {paper}")
    print("Paper        State       Prepared  Rejected  Links  Results  Partial  Review pages  Reviews")
    for pid, record in state["papers"].items():
        if paper and paper != pid:
            continue
        report = record.get("report", {})
        tables = Counter(ref.partition("/")[0] for ref in set(report.get("touched_rows", [])))
        skipped = report.get("skipped", [])
        intentional = sum(
            item.get("kind") == "benchmark"
            and item.get("reason") == "Benchmark facts are ontology-only in the current schema"
            for item in skipped
        )
        prepared = report.get("prepared_facts", max(0, report.get("facts", 0) - len(skipped)))
        rejected = report.get("rejected_facts", max(0, len(skipped) - intentional))
        partial = report.get("partial_chunks", sum(bool(c.get("recovery")) for c in report.get("chunks", [])))
        pages = sorted(review_pages(report))
        review = record.get("review")
        review_count = int(bool(review))
        print(f"{pid:12} {record['status']:11} {prepared:8} {rejected:9} "
              f"{tables['trained_on']:6} {tables['results']:8} {partial:8} "
              f"{len(pages):13} {review_count:7}")
        if paper:
            print("  unresolved pages:", ", ".join(map(str, pages)) or "none")
            print("  intentionally non-row facts:", report.get("non_row_facts", intentional))
            for item in skipped:
                print(f"  p.{item.get('page')} {item.get('kind')} {item.get('entity')}: {item.get('reason')}")
            if review:
                print("Latest targeted review:", review)
