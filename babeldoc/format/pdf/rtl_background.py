"""Keep text on the intended panel of a full-page photographic background."""

import numpy as np
import pymupdf

from babeldoc.format.pdf.document_il.utils.layout_helper import clipped_raster_box


def _luminance(rgb):
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return float(linear @ (0.2126, 0.7152, 0.0722))


def _contrast(a, b):
    return (max(a, b) + 0.05) / (min(a, b) + 0.05)


def _background_luminance(pixels, clear, rect):
    x, y, x2, y2 = rect.irect
    sample = pixels[max(0, y) : max(0, y2), max(0, x) : max(0, x2)]
    available = clear[max(0, y) : max(0, y2), max(0, x) : max(0, x2)]
    if not sample.size or np.count_nonzero(available) < available.size / 2:
        return None
    return _luminance(np.median(sample[available], axis=0) / 255)


def needs_source_frame(page, pdf_page):
    bounds = page.cropbox.box
    width, height = bounds.x2 - bounds.x, bounds.y2 - bounds.y
    if width <= 0 or height <= 0 or page.ocr_sandwich:
        return False
    # Match an actual page-sized bitmap rather than an embedded vector form.
    backgrounds = {
        id(f)
        for f in page.pdf_form
        if (
            f.box
            and f.xobj_id in (-1, None)
            and f.pdf_form_subtype
            and (
                f.pdf_form_subtype.pdf_inline_form
                or (
                    f.pdf_form_subtype.pdf_xobj_form
                    and f.pdf_form_subtype.pdf_xobj_form.xref_id is None
                )
            )
            and (visible := clipped_raster_box(page, f.box)).x <= bounds.x + 0.03 * width
            and visible.x2 >= bounds.x2 - 0.03 * width
            and visible.y <= bounds.y + 0.03 * height
            and visible.y2 >= bounds.y2 - 0.03 * height
        )
    }
    if not backgrounds:
        return False
    try:
        trace = pdf_page.get_texttrace()
    except (RuntimeError, ValueError):
        return False
    spans = [
        s
        for s in trace
        if s["type"] == 0
        and s.get("opacity", 1) >= 0.8
        and s.get("colorspace") in (1, 3)
        and sum(chr(c[0]).isalpha() for c in s["chars"] if 0 <= c[0] <= 0x10FFFF) >= 3
    ]
    if not spans:
        return False
    scale = min(0.5, 360 / max(width, height))
    matrix = pymupdf.Matrix(scale, scale)
    try:
        pix = pdf_page.get_pixmap(
            matrix=matrix, colorspace=pymupdf.csRGB, alpha=False, annots=False
        )
    except (RuntimeError, ValueError):
        return False
    pixels = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
    # Pictures and cards move with the RTL layout. Their current positions
    # cannot predict contrast against the stationary background after mirroring.
    clear = np.ones((pix.height, pix.width), dtype=bool)
    transform = pdf_page.transformation_matrix * pdf_page.rotation_matrix * matrix
    for elements in (page.pdf_form, page.pdf_curve):
        for obj in elements:
            box = obj.box
            if box is None or id(obj) in backgrounds:
                continue
            if (
                box.x <= bounds.x
                and box.x2 >= bounds.x2
                and box.y <= bounds.y
                and box.y2 >= bounds.y2
            ):
                continue
            if elements is page.pdf_form:
                box = clipped_raster_box(page, box)
            area = (pymupdf.Rect(box.x, box.y, box.x2, box.y2) * transform).irect
            clear[
                max(0, area.y0) : max(0, area.y1), max(0, area.x0) : max(0, area.x1)
            ] = False
    for span in spans:
        rect = pymupdf.Rect(span["bbox"]) * pdf_page.rotation_matrix * matrix
        # Source coordinates above and the raster below use the rotated page.
        # RTL moves along the native x axis, which is vertical after a quarter turn.
        mirror = pymupdf.Rect(rect)
        if pdf_page.rotation in (90, 270):
            mirror.y0, mirror.y1 = pix.height - rect.y1, pix.height - rect.y0
        else:
            mirror.x0, mirror.x1 = pix.width - rect.x1, pix.width - rect.x0
        color = np.asarray(span["color"], dtype=float).reshape(-1)
        if color.size == 1:
            color = np.repeat(color, 3)
        if color.size != 3:
            continue
        ink = _luminance(color)
        here, there = (
            _background_luminance(pixels, clear, rect),
            _background_luminance(pixels, clear, mirror),
        )
        if here is not None and there is not None:
            original, reflected = _contrast(ink, here), _contrast(ink, there)
            if original >= 3.5 and reflected < 3 and reflected < 0.65 * original:
                return True
    return False
