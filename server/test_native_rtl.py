"""Regressions at the native-parser / RTL layout and output boundaries."""
from types import SimpleNamespace

import pymupdf
from babeldoc.format.pdf import high_level
from babeldoc.format.pdf.translation_config import TranslateResult
from babeldoc.rust_parser_service import parse_pdf_to_il

from server.test_page_fonts import HEADING
from server.test_page_fonts import _strip_page


def test_selected_page_retains_background_and_invisible_text(tmp_path):
    source = tmp_path / "slides.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page()
        page = pdf.new_page(width=300, height=200)
        page.draw_rect(page.rect, color=None, fill=(0.2, 0.4, 0.7))
        page.insert_text((30, 50), "Visible")
        page.insert_text((30, 80), "Hidden", render_mode=3)
        pdf.save(source)
    doc = parse_pdf_to_il(source, pages="2", debug=True, working_dir=tmp_path)
    assert doc.total_pages == 2
    [page] = doc.page
    assert page.page_number == 1
    assert any(c.debug_info and c.source_paint for c in page.pdf_curve)
    assert "".join(c.char_unicode for c in page.pdf_character if c.render_mode == 3) == "Hidden"
    assert (tmp_path / "create_il.debug.json").stat().st_size > 0


def test_output_finalization_preserves_arabic_search_and_appearance(tmp_path):
    pdf_path = tmp_path / "mono.pdf"
    with _strip_page() as pdf:
        pdf.save(pdf_path)
    with pymupdf.open(pdf_path) as pdf:
        pixels = pdf[0].get_pixmap().samples
        assert not pdf[0].search_for(HEADING)
    result = TranslateResult(mono_pdf_path=pdf_path, dual_pdf_path=None)
    config = SimpleNamespace(use_rtl_pipeline=True, get_working_file_path=tmp_path.joinpath)
    high_level.fix_cmap(result, config)
    with pymupdf.open(pdf_path) as pdf:
        assert pdf[0].search_for(HEADING)
        assert pdf[0].get_pixmap().samples == pixels
