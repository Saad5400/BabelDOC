"""Adapt native parser output to the intermediate objects used by the RTL stages."""

from itertools import pairwise

import orjson

from babeldoc.format.pdf.document_il import il_version_1 as il
from babeldoc.format.pdf.document_il.utils.matrix_helper import matrix_to_bytes
from babeldoc.format.pdf.document_il.utils.style_helper import BLACK
from babeldoc.format.pdf.document_il.utils.zstd_helper import zstd_compress

_RENDER_MODES = (
    "Fill",
    "Stroke",
    "FillThenStroke",
    "Invisible",
    "FillClip",
    "StrokeClip",
    "FillThenStrokeClip",
    "ClipOnly",
)


def _scope(scope):
    return -1 if scope == "PageMainStream" else scope["FormXobject"]["xobj_id"]


def _order(order):
    return order.get("Original", {}).get("order")


def _character(char, styles, ocr):
    glyph = char["payload"]["SourceGlyph"]
    decoded = glyph["decode"]
    text = (
        decoded["Decoded"]["text"]
        if "Decoded" in decoded
        else f"(cid:{decoded['FallbackCid']['cid']})"
    )
    style = styles[char["style"]]
    return il.PdfCharacter(
        pdf_style=il.PdfStyle(
            font_id=style.font_id,
            font_size=style.font_size,
            graphic_state=BLACK if ocr else style.graphic_state,
        ),
        box=il.Box(**char["bounding_box"]),
        visual_bbox=il.VisualBbox(il.Box(**glyph["visual_bbox"])),
        pdf_character_id=glyph["cid"],
        char_unicode=text,
        vertical=char["vertical"],
        scale=char["scale"],
        advance=char["advance"],
        xobj_id=_scope(glyph["scope"]),
        render_order=None if ocr else _order(char["render_order"]),
        sub_render_order=0,
        render_mode=_RENDER_MODES.index(glyph["render_mode"]) or None,
    )


def _xobject(obj, fonts):
    matrix = obj["inverse_ctm"]
    # PDF content streams require decimal notation, including for a tiny shear.
    op = matrix_to_bytes(tuple(matrix[key] for key in "abcdef")) if matrix else b" "
    return il.PdfXobject(
        box=il.Box(**obj["bounding_box"]) if obj["bounding_box"] else None,
        xobj_id=obj["xobj_id"],
        xref_id=obj["xref_id"],
        pdf_font=[fonts[i] for i in obj["fonts"]],
        base_operations=il.BaseOperations(zstd_compress(op)),
    )


def _has_joined_stencil_images(pdf_page, page, xrefs):
    """Recognize rows of ink fragments painted with tiny colors and larger masks.

    A single bitmap can move rigidly under RTL mirroring. Moving adjacent
    fragments independently reverses the words they paint and detaches any
    interleaved vector glyphs. Keep the source frame for such a page.
    """
    if len(page.pdf_form) < 2:
        return False

    doc = pdf_page.parent
    stencils = set()
    for image in pdf_page.get_images(full=True):
        _, mask, width, height, _, _, _, name, _, owner = image
        if not 0 < mask < doc.xref_length() or width > 2 or height > 2:
            continue
        if doc.xref_get_key(mask, "BitsPerComponent") != ("int", "1"):
            continue
        kind, value = doc.xref_get_key(mask, "Width")
        if kind == "int" and int(value) > width:
            stencils.add((owner, name))

    if not stencils:
        return False

    rows = {}
    for form in page.pdf_form:
        image = form.pdf_form_subtype.pdf_xobj_form
        if image is None or (xrefs.get(form.xobj_id, 0), image.do_args) not in stencils:
            continue
        box = form.box
        height = box.y2 - box.y
        if height > 0 and box.x2 > box.x:
            row = (form.xobj_id, round(box.y), round(box.y2))
            rows.setdefault(row, []).append((box.x, box.x2, height))
    for spans in rows.values():
        spans.sort()
        for (left, end, height), (start, right, _) in pairwise(spans):
            if (
                right > end
                and max(end - left, right - start) >= 2 * height
                and abs(start - end) <= height / 2
            ):
                return True
    return False


def _page(session, index, fonts, states, pdf, ocr, visual_roundtrip):
    metadata, curve_paint, form_paint = session.rtl_page(index)
    number, box, objects, font_ids, styles, chars, curves, forms = orjson.loads(
        metadata
    )
    media = il.Box(**box)
    if pdf[number].rotation in (90, 270) and not visual_roundtrip:
        media = il.Box(box["y2"], box["x"], box["y"], box["x2"])
    page = il.Page(
        page_number=number,
        cropbox=il.Cropbox(il.Box(**box)),
        mediabox=il.Mediabox(media),
        pdf_font=[fonts[i] for i in font_ids],
        pdf_xobject=[_xobject(obj, fonts) for obj in objects],
    )
    styles = [
        il.PdfStyle(
            font_id=s["font_key"],
            font_size=s["font_size"],
            graphic_state=states[s["graphic_state"]],
        )
        for s in styles
    ]
    page.pdf_character = [_character(c, styles, ocr) for c in chars]
    for (bounds, scope, order, matrix, gs), paint in zip(
        curves, curve_paint, strict=True
    ):
        page.pdf_curve.append(
            il.PdfCurve(
                box=il.Box(**bounds),
                graphic_state=states[gs],
                ctm=matrix,
                debug_info=True,
                xobj_id=_scope(scope),
                render_order=_order(order),
                source_paint=bytes(paint),
            )
        )
    xrefs = {obj.xobj_id: obj.xref_id for obj in page.pdf_xobject}
    for (bounds, scope, order, matrix, gs, target), paint in zip(
        forms, form_paint, strict=True
    ):
        if target is None:
            subtype = il.PdfFormSubtype(pdf_inline_form=il.PdfInlineForm())
        else:
            name, target_id = target
            subtype = il.PdfFormSubtype(
                pdf_xobj_form=il.PdfXobjForm(xref_id=xrefs.get(target_id), do_args=name)
            )
        page.pdf_form.append(
            il.PdfForm(
                box=il.Box(**bounds),
                graphic_state=states[gs],
                pdf_matrix=il.PdfMatrix(**matrix),
                ctm=[matrix[k] for k in "abcdef"],
                pdf_form_subtype=subtype,
                xobj_id=_scope(scope),
                render_order=_order(order),
                source_paint=bytes(paint),
            )
        )
    if not ocr:
        page.has_joined_stencil_images = _has_joined_stencil_images(
            pdf[number], page, xrefs
        )
    return page


def materialize_document(
    session, pdf, *, monitor=None, ocr=False, visual_roundtrip=False
):
    font_json, instructions = session.rtl_resources()
    fonts = [
        il.PdfFont(
            name=f["name"],
            font_id=f["source_key"],
            xref_id=f["xref_id"],
            encoding_length=f["encoding_length"],
            font_subtype=f["font_subtype"],
            type3_em_height=f["type3_em_height"],
            **f["style_flags"],
        )
        for f in orjson.loads(font_json)
    ]
    states = [il.GraphicState(passthrough_per_char_instruction=s) for s in instructions]
    pages = []
    for index in range(session.page_count):
        if monitor is not None:
            monitor.raise_if_cancelled()
        pages.append(_page(session, index, fonts, states, pdf, ocr, visual_roundtrip))
    return il.Document(page=pages, total_pages=pdf.page_count)
