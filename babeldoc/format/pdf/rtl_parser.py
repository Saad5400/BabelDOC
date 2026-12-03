"""Adapt native parser output to the intermediate objects used by the RTL stages."""

import orjson

from babeldoc.format.pdf.document_il import il_version_1 as il
from babeldoc.format.pdf.document_il.utils.layout_helper import (
    OCR_SANDWICH_INVISIBLE_SHARE,
)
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


def _classify_stencils(pdf_page, page, xrefs, chars, config):
    """Recognize rows of ink fragments painted with tiny colors and larger masks.

    A single bitmap can move rigidly under RTL mirroring. Moving adjacent
    fragments independently reverses the words they paint and detaches any
    interleaved vector glyphs. Keep the source frame for such a page.
    """
    if not page.pdf_form:
        return

    doc = pdf_page.parent
    stencils = {}
    for image in pdf_page.get_images(full=True):
        xref, mask, width, height, _, _, _, name, _, owner = image
        if not 0 < mask < doc.xref_length() or width > 2 or height > 2:
            continue
        if doc.xref_get_key(mask, "BitsPerComponent") != ("int", "1"):
            continue
        kind, value = doc.xref_get_key(mask, "Width")
        if kind == "int" and int(value) > width:
            stencils[owner, name] = xref

    if not stencils:
        return

    placed = []
    for form in page.pdf_form:
        image = form.pdf_form_subtype.pdf_xobj_form
        if (
            image is not None
            and (key := (xrefs.get(form.xobj_id, 0), image.do_args)) in stencils
        ):
            placed.append((form, stencils[key]))
    from babeldoc.format.pdf import rtl_stencils

    page.has_joined_stencil_images = rtl_stencils.joined_fragments(f for f, _ in placed)
    if (
        config is not None
        and not config.skip_translation
        and not config.only_parse_generate_pdf
    ):
        rtl_stencils.match_text(
            page,
            chars,
            placed,
            doc,
            config.image_text_regions_for_page(page.page_number),
        )


def _page(session, index, fonts, states, pdf, ocr, visual_roundtrip, config, clips):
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
    # A mixed document can enter the OCR lane even though this page retained
    # its digital text. Preserve its alpha and drawing order in that case.
    regions = config.image_text_regions_for_page(number) if config is not None else None
    page.ocr_sandwich = (
        not regions
        and bool(chars)
        and sum(
            c["payload"]["SourceGlyph"]["render_mode"] == "Invisible" for c in chars
        )
        >= OCR_SANDWICH_INVISIBLE_SHARE * len(chars)
    )
    page_ocr = ocr and page.ocr_sandwich
    page.pdf_character = [_character(c, styles, page_ocr) for c in chars]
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
    # Several draws can share a placement but expose different parts of it.
    # Keep those parts together and give their OCR labels the same displacement.
    if clips:
        by_index = dict(clips)
        cropped = {}
        for i, form in enumerate(page.pdf_form):
            target = form.pdf_form_subtype.pdf_xobj_form
            if target is not None and target.xref_id is not None:
                continue
            b = form.box
            raw = (b.x, b.y, b.x2, b.y2)
            visible = by_index.get(i, raw)
            if raw in cropped:
                x, y, x2, y2 = cropped[raw]
                visible = (
                    min(x, visible[0]),
                    min(y, visible[1]),
                    max(x2, visible[2]),
                    max(y2, visible[3]),
                )
            cropped[raw] = tuple(visible)
        page.raster_clip_boxes = sorted(
            (raw, visible) for raw, visible in cropped.items() if raw != visible
        )
    if not page_ocr:
        _classify_stencils(pdf[number], page, xrefs, chars, config)
    return page


def materialize_document(
    session, pdf, *, monitor=None, ocr=False, visual_roundtrip=False, config=None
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
    clips = session.rtl_raster_clip_boxes()
    for index in range(session.page_count):
        if monitor is not None:
            monitor.raise_if_cancelled()
        pages.append(
            _page(
                session,
                index,
                fonts,
                states,
                pdf,
                ocr,
                visual_roundtrip,
                config,
                clips[index],
            )
        )
    return il.Document(page=pages, total_pages=pdf.page_count)
