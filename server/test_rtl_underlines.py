from types import SimpleNamespace

from babeldoc.format.pdf import rtl_underlines
from babeldoc.format.pdf.document_il import il_version_1 as il


def _glyph(x, y, text, style):
    box = il.Box(x, y, x + 5, y + 10)
    return il.PdfCharacter(
        box=box,
        visual_bbox=il.VisualBbox(il.Box(x, y - 2, x + 5, y + 7)),
        char_unicode=text,
        pdf_style=style,
        xobj_id=-1,
    )


def _rule(x, x2, y):
    return il.PdfCurve(xobj_id=-1, box=il.Box(x, y - 0.5, x2, y))


def test_underlined_source_rows_become_one_rule_under_the_new_line():
    style = il.PdfStyle(
        font_size=10, font_id="source", graphic_state=il.GraphicState("0 g")
    )
    chars = [_glyph(x, y, "x", style) for y in (50, 36) for x in (10, 15, 20)]
    p = il.PdfParagraph(
        xobj_id=-1,
        unicode="first row second row",
        pdf_style=style,
        pdf_paragraph_composition=[
            il.PdfParagraphComposition(pdf_character=c) for c in chars
        ],
    )
    rules = [_rule(10, 20, 49), _rule(20, 25, 49), _rule(10, 25, 35)]
    border = _rule(0, 90, 49)
    # One source rule was grouped with a formula by the styles stage.
    p.pdf_paragraph_composition.append(
        il.PdfParagraphComposition(pdf_formula=il.PdfFormula(pdf_curve=[rules[1]]))
    )
    page = il.Page(pdf_curve=[border, rules[0], rules[2]], pdf_paragraph=[p])
    plan = rtl_underlines.capture(il.Document(page=[page]))
    mapping = SimpleNamespace(fontid2fontpath={})
    # An unchanged or skipped translation leaves the source drawing in place.
    rtl_underlines.apply(plan, mapping)
    assert page.pdf_curve == [border, rules[0], rules[2]]
    p.unicode = "نص"
    p.pdf_paragraph_composition = [
        il.PdfParagraphComposition(pdf_character=_glyph(x, 35, "ن", style))
        for x in (60, 65)
    ]
    rtl_underlines.apply(plan, mapping)
    assert len(page.pdf_curve) == 2 and page.pdf_curve[0] is border
    line = page.pdf_curve[1]
    assert line.box.x == 60 and line.box.x2 == 70
    assert line.box.y2 < 33
    assert line.pdf_original_path_primitive.op == "re"


def test_partial_emphasis_and_a_grid_edge_are_not_full_text_underlines():
    style = il.PdfStyle(font_size=10)
    chars = [_glyph(x, 50, "x", style) for x in (10, 15, 20, 25, 30, 35)]
    for curves in ([_rule(0, 70, 49)], [_rule(10, 15, 49), _rule(32, 40, 49)]):
        assert not rtl_underlines._line_rules(chars, curves, [49] * len(curves))


def test_short_cell_border_touching_vertical_sides_stays_in_place():
    style = il.PdfStyle(font_size=10)
    chars = [_glyph(x, 50, "x", style) for x in (10, 15, 20)]
    p = il.PdfParagraph(
        xobj_id=-1,
        unicode="xxx",
        pdf_paragraph_composition=[
            il.PdfParagraphComposition(pdf_character=c) for c in chars
        ],
    )
    edge = _rule(10, 25, 49)
    side = il.PdfCurve(xobj_id=-1, box=il.Box(10, 49, 10.5, 70))
    page = il.Page(pdf_curve=[edge, side], pdf_paragraph=[p])
    assert not any(
        items for _, items in rtl_underlines.capture(il.Document(page=[page]))
    )
