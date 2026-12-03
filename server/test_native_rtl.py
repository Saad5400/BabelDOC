"""Regressions at the native-parser / RTL layout and output boundaries."""
from types import SimpleNamespace

import pymupdf
import pytest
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


def test_nearly_axis_aligned_form_keeps_its_text_and_table_rules(tmp_path):
    """A tiny shear in a placed table must serialize as a legal PDF number."""
    from babeldoc.format.pdf.translation_config import TranslationConfig
    from babeldoc.format.pdf.translation_config import WatermarkOutputMode

    source = tmp_path / "placed-table.pdf"
    with pymupdf.open() as table, pymupdf.open() as slides:
        cell = table.new_page(width=180, height=60)
        cell.draw_rect((2, 2, 178, 58), color=(0, 0, 0))
        cell.insert_text((10, 35), "Visible table cell")
        page = slides.new_page(width=300, height=150)
        page.show_pdf_page(pymupdf.Rect(50, 40, 230, 100), table, 0)
        wrapper = next(xref for xref, _, parent, _ in page.get_xobjects() if parent == 0)
        slides.xref_set_key(wrapper, "Matrix", "[1 0 0.00000001 1 50 50]")
        slides.save(source)

    config = TranslationConfig(
        input_file=str(source), lang_in="en", lang_out="ar", translator=None,
        doc_layout_model=object(), output_dir=str(tmp_path), no_dual=True,
        only_parse_generate_pdf=True, skip_scanned_detection=True,
        watermark_output_mode=WatermarkOutputMode.NoWatermark,
    )
    result = high_level.translate(config)
    with pymupdf.open(source) as original, pymupdf.open(result.mono_pdf_path) as output:
        assert output[0].search_for("Visible table cell")
        assert output[0].get_pixmap().samples == original[0].get_pixmap().samples


@pytest.mark.parametrize(
    ("gap", "masked", "expected"),
    [(0, True, [10, 90]), (65, True, [210, 65]), (0, False, [210, 130])],
    ids=["joined-stencils", "separate-stencils", "ordinary-images"],
)
def test_rtl_preserves_fragment_order_and_mirrors_independent_images(tmp_path, gap, masked, expected):
    from babeldoc.format.pdf.document_il.midend.typesetting import Typesetting

    source = tmp_path / "stencil-text.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=300, height=120)
        page.insert_text((10, 90), "Visible source text")
        for left, ink in [(10, 10), (90 + gap, 160)]:
            color = pymupdf.Pixmap(pymupdf.csRGB, 2, 2, bytes([ink, 0, 0] * 4), False)
            xref = page.insert_image(
                pymupdf.Rect(left, 20, left + 80, 40), pixmap=color, keep_proportion=False
            )
            if masked:
                mask = pdf.get_new_xref()
                pdf.update_object(
                    mask, "<< /Type /XObject /Subtype /Image /Width 80 /Height 20 "
                    "/ColorSpace /DeviceGray /BitsPerComponent 1 >>",
                )
                pdf.update_stream(mask, bytes([0b11100111] * 200))
                pdf.xref_set_key(xref, "SMask", f"{mask} 0 R")
        pdf.save(source)

    [page] = parse_pdf_to_il(source).page
    assert [form.box.x for form in page.pdf_form] == [10, 90 + gap]
    Typesetting.__new__(Typesetting)._mirror_page_layout(page)
    assert [form.box.x for form in page.pdf_form] == expected
