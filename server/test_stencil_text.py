"""Transparent text over a painted word must become one visible translation."""

from types import SimpleNamespace

import pymupdf
import pytest
from babeldoc import _rust_il
from babeldoc.format.pdf import rtl_stencils
from babeldoc.format.pdf import rtl_underlines
from babeldoc.format.pdf.document_il import il_version_1 as il
from babeldoc.format.pdf.rtl_parser import materialize_document


def _source(tmp_path, text_offset=0):
    source = tmp_path / "colored-label.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=260, height=100)
        color = pymupdf.Pixmap(pymupdf.csRGB, 2, 2, bytes([0, 103, 112] * 4), False)
        xref = page.insert_image(
            pymupdf.Rect(10, 20, 100, 45), pixmap=color, keep_proportion=False
        )
        mask = pdf.get_new_xref()
        pdf.update_object(
            mask,
            "<< /Type /XObject /Subtype /Image /Width 96 /Height 24 "
            "/ColorSpace /DeviceGray /BitsPerComponent 1 >>",
        )
        pdf.update_stream(mask, bytes([0b11100111] * 288))
        pdf.xref_set_key(xref, "SMask", f"{mask} 0 R")
        page.insert_text(
            (10 + text_offset, 38), "Word label ", fontsize=14, fill_opacity=0
        )
        page.insert_text((80, 36), "OCR", fontsize=8, render_mode=3)
        pdf.save(source)
    return source


def _parsed(source, *, translate=True, ocr=False):
    with pymupdf.open(source) as pdf:
        config = SimpleNamespace(
            skip_translation=not translate,
            only_parse_generate_pdf=False,
            image_text_regions_for_page=lambda _n: [(10, 55, 100, 80)],
        )
        session = _rust_il.parse_prepared_pdf(str(source))
        return materialize_document(session, pdf, config=config, ocr=ocr)


@pytest.mark.parametrize(
    "translated", [False, True], ids=["preserved-source", "translated"]
)
def test_original_paint_is_replaced_only_for_a_translated_paragraph(
    tmp_path, translated
):
    doc = _parsed(_source(tmp_path))
    [page] = doc.page
    assert len(page.stencil_text_runs) == 1
    assert not any(c.render_mode == 3 for c in page.pdf_character)
    # The paragraph finder can trim spaces before handing the run to the translator.
    chars = [c for c in page.pdf_character if c.char_unicode.strip()]
    style = chars[0].pdf_style
    paragraph = il.PdfParagraph(
        unicode="Word label",
        pdf_style=style,
        pdf_paragraph_composition=[
            il.PdfParagraphComposition(pdf_line=il.PdfLine(pdf_character=chars))
        ],
    )
    page.pdf_paragraph = [paragraph]
    plan = rtl_stencils.capture(doc)
    if translated:
        paragraph.unicode = "عنوان"
        paragraph.pdf_paragraph_composition = [
            il.PdfParagraphComposition(
                pdf_same_style_unicode_characters=il.PdfSameStyleUnicodeCharacters(
                    unicode="عنوان", pdf_style=style
                )
            )
        ]
    rtl_stencils.apply(plan)
    if translated:
        assert not page.pdf_form
        output = paragraph.pdf_paragraph_composition[
            0
        ].pdf_same_style_unicode_characters.pdf_style
        assert (
            output.graphic_state.passthrough_per_char_instruction
            == "0.000000 0.403922 0.439216 rg 0.000000 0.403922 0.439216 RG"
        )
        assert style.graphic_state is not output.graphic_state
    else:
        assert len(page.pdf_form) == 1
        assert paragraph.pdf_style is style


@pytest.mark.parametrize(("offset", "translate"), [(0, False), (130, True)])
def test_unrelated_hidden_text_and_parse_only_leave_the_artwork_intact(
    tmp_path, offset, translate
):
    [page] = _parsed(_source(tmp_path, text_offset=offset), translate=translate).page
    assert not page.stencil_text_runs
    assert len(page.pdf_form) == 1
    assert any(c.render_mode == 3 for c in page.pdf_character)


def test_document_ocr_mode_preserves_paint_order_on_a_digital_page(tmp_path):
    [page] = _parsed(_source(tmp_path), ocr=True).page
    assert len(page.stencil_text_runs) == 1
    assert all(c.render_order is not None for c in page.pdf_character)


def test_replaced_rtl_title_can_grow_into_clear_space_but_stops_at_a_logo():
    from babeldoc.format.pdf.document_il.midend.typesetting import Typesetting

    title = il.PdfParagraph(
        box=il.Box(225, 70, 280, 88),
        pdf_style=il.PdfStyle(font_size=20),
        layout_label="title",
        replaced_stencil_text=True,
    )
    page = il.Page(
        cropbox=il.Cropbox(il.Box(0, 0, 300, 110)),
        pdf_paragraph=[title],
        pdf_form=[il.PdfForm(box=il.Box(85, 65, 130, 95))],
    )
    renderer = Typesetting.__new__(Typesetting)
    renderer.is_rtl = True
    renderer._prefit_stencil_title(title, page, [SimpleNamespace(width=200)])
    assert (title.box.x, title.box.x2) == (132, 280)


def test_only_the_original_title_underline_follows_the_rendered_glyphs(tmp_path):
    # The rule originally sat just below a short heading. The translated glyph
    # has a descender below that rule, and a prior RTL relocation is already in effect.
    font = pymupdf.Font("helv")
    path = tmp_path / "fixture-font"
    path.write_bytes(font.buffer)
    style = il.PdfStyle(font_size=20, font_id="helv")
    para = il.PdfParagraph(
        box=il.Box(10, 30, 70, 49),
        pdf_style=style,
        layout_label="title",
        replaced_stencil_text=True,
    )
    rule = il.PdfCurve(
        box=il.Box(10, 29, 70, 30), relocation_transform=[1, 0, 0, 1, 5, 0]
    )
    divider = il.PdfCurve(box=il.Box(1, 28, 250, 29))
    page = il.Page(pdf_curve=[divider, rule])
    assert rtl_underlines._source_underline(page, para) is rule
    char = il.PdfCharacter(
        char_unicode="g",
        box=il.Box(105, 29, 117, 49),
        pdf_style=style,
        pdf_character_id=font.has_glyph(ord("g")),
    )
    para.pdf_paragraph_composition = [il.PdfParagraphComposition(pdf_character=char)]
    para.unicode = "g"
    paint = SimpleNamespace(paragraph=para, source="Title", rules=[rule])
    rtl_underlines.apply(
        [(page, [paint])], SimpleNamespace(fontid2fontpath={"helv": path})
    )
    changed = page.pdf_curve[-1]
    assert page.pdf_curve[0] is divider and len(page.pdf_curve) == 2
    assert changed.box.y2 < char.box.y
    assert 100 < changed.box.x < changed.box.x2 < 125
    assert divider.box == il.Box(1, 28, 250, 29)
