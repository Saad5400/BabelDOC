"""Parse PDFs through the Rust extension for maintainer-facing Python tools."""

from __future__ import annotations

import json
from pathlib import Path

import pymupdf

from babeldoc.format.pdf.document_il import il_version_1
from babeldoc.format.pdf.document_il.xml_converter import XMLConverter
from babeldoc.format.pdf.rtl_parser import materialize_document


def _page_indexes(pages: str | None, page_count: int) -> list[int] | None:
    if not pages:
        return None

    ranges: list[tuple[int, int]] = []
    for part in pages.split(","):
        part = part.strip()
        if "-" in part:
            start, end = part.split("-")
            ranges.append((int(start) if start else 1, int(end) if end else -1))
        else:
            page = int(part)
            ranges.append((page, page))

    return [
        page_index
        for page_index in range(page_count)
        if any(
            start <= page_index + 1 and (end == -1 or page_index + 1 <= end)
            for start, end in ranges
        )
    ]


def parse_pdf_to_il(
    pdf_path: str | Path,
    *,
    pages: str | None = None,
    working_dir: str | Path | None = None,
    debug: bool = False,
) -> il_version_1.Document:
    """Return the legacy IL dataclasses from the Rust parser artifact."""
    from babeldoc import _rust_il

    pdf_path = Path(pdf_path)
    with pymupdf.open(pdf_path) as pdf:
        session = _rust_il.parse_prepared_pdf(
            str(pdf_path), json.dumps({"pages": _page_indexes(pages, pdf.page_count)})
        )
        document = materialize_document(session, pdf)
    if debug and working_dir is not None:
        path = Path(working_dir) / "create_il.debug.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        XMLConverter().write_json(document, path)
    return document
