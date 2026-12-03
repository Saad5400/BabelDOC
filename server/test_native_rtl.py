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


@pytest.mark.parametrize(
    "offset,form_width,expected_x", [(-100, 500, 200), (30, 80, 190)]
)
def test_translated_form_mirrors_in_page_space(offset, form_width, expected_x):
    from babeldoc.format.pdf.document_il import il_version_1 as il
    from babeldoc.format.pdf.document_il.midend.typesetting import Typesetting

    # Both the wrapper bounds and its placed child are already in page space.
    frame = il.Box(0, 0, 300, 100)
    bounds = il.Box(offset, 0, offset + form_width, 100)
    form = il.PdfForm(
        box=bounds,
        pdf_matrix=il.PdfMatrix(a=1, b=0, c=0, d=1, e=offset, f=0),
        pdf_form_subtype=il.PdfFormSubtype(pdf_xobj_form=il.PdfXobjForm(xref_id=9)),
        xobj_id=-1,
    )
    child = il.PdfForm(box=il.Box(60, 10, 100, 40), xobj_id=1)
    page = il.Page(
        cropbox=il.Cropbox(frame),
        pdf_form=[form, child],
        pdf_xobject=[
            il.PdfXobject(
                xobj_id=1, xref_id=9, box=il.Box(offset, 0, offset + form_width, 100)
            )
        ],
    )
    Typesetting.__new__(Typesetting)._mirror_page_layout(page)
    if offset < 0:
        assert child.box.x == expected_x and form.box.x == offset
    else:
        assert form.box.x == expected_x and child.box.x == 60


@pytest.mark.parametrize("split,expected", [(True, True), (False, False)])
def test_full_page_background_keeps_text_on_a_readable_panel(tmp_path, split, expected):
    from babeldoc.format.pdf.rtl_background import needs_source_frame

    path = tmp_path / "cover.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=300, height=180)
        colors = (
            bytes([235, 235, 235] if split else [5, 55, 70]) * 50
            + bytes([5, 55, 70]) * 50
        ) * 60
        photo = pymupdf.Pixmap(pymupdf.csRGB, 100, 60, colors, False)
        page.insert_image(page.rect, pixmap=photo)
        page.insert_text((165, 85), "Course title", fontsize=18, color=(1, 1, 1))
        pdf.save(path)
    [parsed] = parse_pdf_to_il(path).page
    with pymupdf.open(path) as pdf:
        assert needs_source_frame(parsed, pdf[0]) is expected


def test_independent_foreground_picture_is_not_a_background_panel(tmp_path):
    from babeldoc.format.pdf.rtl_background import needs_source_frame

    path = tmp_path / "foreground.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=300, height=180)
        for rect, rgb in [(page.rect, (255,255,255)), (pymupdf.Rect(0,50,145,110),(0,0,0))]:
            image=pymupdf.Pixmap(pymupdf.csRGB,8,8,bytes(rgb)*64,False)
            page.insert_image(rect,pixmap=image,keep_proportion=False)
        page.insert_text((170,85),"Black heading",fontsize=18,color=(0,0,0))
        doc.save(path)
    [parsed]=parse_pdf_to_il(path).page
    with pymupdf.open(path) as doc:
        assert not needs_source_frame(parsed,doc[0])


def test_cropped_raster_and_its_labels_mirror_about_the_visible_window(tmp_path):
    from babeldoc.format.pdf.document_il import il_version_1 as il
    from babeldoc.format.pdf.document_il.midend.typesetting import Typesetting

    src = tmp_path / "cropped-screenshot.pdf"
    with pymupdf.open() as pdf:
        p = pdf.new_page(width=300, height=150)
        image = pymupdf.Pixmap(pymupdf.csRGB, 8, 8, bytes([0, 100, 120] * 64), False)
        p.insert_image(
            pymupdf.Rect(-50, 0, 460, 150), pixmap=image, keep_proportion=False
        )
        stream = p.get_contents()[0]
        pdf.update_stream(
            stream, b"q 20 25 110 80 re W n " + pdf.xref_stream(stream) + b" Q"
        )
        pdf.save(src)
    [page] = parse_pdf_to_il(src).page
    [form] = page.pdf_form
    box = form.box
    assert (box.x, box.x2) == (-50, 460)
    region = [box.x, box.y, box.x2, box.y2]
    label = il.PdfParagraph(box=il.Box(40, 40, 60, 55), raster_region=region.copy())
    page.pdf_paragraph = [label]
    Typesetting.__new__(Typesetting)._mirror_page_layout(page)
    assert form.box.x == 100
    assert label.box.x == 190 and label.raster_region[0] == 100


def test_solid_text_after_a_pattern_does_not_inherit_its_obsolete_pattern_name(tmp_path):
    source = tmp_path / "pattern-to-solid.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=200,height=80)
        page.insert_text((10,20),"seed",fontname="helv")
        pattern=doc.get_new_xref()
        doc.update_object(pattern,"<< /Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 "
                          "/BBox [0 0 4 4] /XStep 4 /YStep 4 /Resources << >> >>")
        doc.update_stream(pattern,b"0 0 1 rg 0 0 2 2 re f")
        res=int(doc.xref_get_key(page.xref,"Resources")[1].split()[0])
        doc.xref_set_key(res,"Pattern",f"<< /Tile {pattern} 0 R >>")
        doc.update_stream(page.get_contents()[0],
            b"/Pattern cs /Tile scn 0 0 10 10 re f /Pattern CS /Tile SCN "
            b"/DeviceRGB cs 1 0 0 sc BT /helv 12 Tf 20 30 Td (Visible) Tj ET")
        doc.save(source)
    [p]=parse_pdf_to_il(source).page
    assert any(b"/Tile scn" in curve.source_paint for curve in p.pdf_curve)
    instruction=p.pdf_character[0].pdf_style.graphic_state.passthrough_per_char_instruction
    assert "/Tile scn" not in instruction and "/Tile SCN" in instruction
    assert "/DeviceRGB cs" in instruction and "1 0 0 sc" in instruction
