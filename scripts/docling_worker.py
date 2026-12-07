"""Local-only Docling conversion; executed in an isolated Python environment."""
from pathlib import Path
import hashlib
import json
import sys
from importlib.metadata import version


def main():
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    pdf, output = map(Path, sys.argv[1:])
    options = PdfPipelineOptions(do_ocr=False, do_table_structure=True,
                                 enable_remote_services=False)
    options.table_structure_options.do_cell_matching = False
    converter = DocumentConverter(format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_options=options)
    })
    result = converter.convert(pdf, raises_on_error=True)
    doc = result.document
    def box(bbox, height):
        b = bbox.to_top_left_origin(height)
        return [float(b.l), float(b.t), float(b.r), float(b.b)]
    pages = {str(n): {"width": float(p.size.width), "height": float(p.size.height),
                      "tables": []} for n, p in doc.pages.items()}
    for table in doc.tables:
        if len(table.prov) != 1:
            continue  # never infer the source page of a multi-page table
        prov = table.prov[0]
        page = pages[str(prov.page_no)]
        height = page["height"]
        cells = []
        for cell in table.data.table_cells:
            if cell.bbox is None:
                continue
            cells.append({"r0": cell.start_row_offset_idx, "r1": cell.end_row_offset_idx,
                          "c0": cell.start_col_offset_idx, "c1": cell.end_col_offset_idx,
                          "text": cell.text, "bbox": box(cell.bbox, height)})
        page["tables"].append({"bbox": box(prov.bbox, height),
                                "rows": table.data.num_rows, "cols": table.data.num_cols,
                                "cells": cells})
    if not pages:
        raise RuntimeError("Docling produced no pages")
    output.write_text(json.dumps({"format": 1, "source_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
                                  "docling_version": version("docling"), "pages": pages},
                                 ensure_ascii=False, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
