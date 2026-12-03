"""Match a painted word to the transparent text some slide exporters place after it."""

import logging
from collections import Counter
from dataclasses import dataclass
from dataclasses import replace
from itertools import pairwise

import pymupdf

from babeldoc.format.pdf.document_il import il_version_1 as il
from babeldoc.format.pdf.document_il.utils.layout_helper import (
    iter_paragraph_characters,
)

logger = logging.getLogger(__name__)


def joined_fragments(forms):
    rows = {}
    for form in forms:
        box = form.box
        height = box.y2 - box.y
        if height > 0 and box.x2 > box.x:
            row = (form.xobj_id, round(box.y), round(box.y2))
            rows.setdefault(row, []).append((box.x, box.x2, height))
    for spans in rows.values():
        for (left, end, height), (start, right, _) in pairwise(sorted(spans)):
            if (
                right > end
                and max(end - left, right - start) >= 2 * height
                and abs(start - end) <= height / 2
            ):
                return True
    return False


def _solid_ink(doc, xref):
    # Called only for small (at most 2x2) color tiles with a known binary mask.
    try:
        pix = pymupdf.Pixmap(doc, xref)
        if not pix.colorspace or pix.alpha or pix.width > 2 or pix.height > 2:
            return None
        rgb = pymupdf.Pixmap(pymupdf.csRGB, pix).samples
    except (RuntimeError, ValueError):
        logger.debug("Cannot read stencil ink at xref %s", xref, exc_info=True)
        return None
    if rgb != rgb[:3] * (len(rgb) // 3):
        return None
    color = " ".join(f"{value / 255:.6f}" for value in rgb[:3])
    return f"{color} rg {color} RG"


def _inside(x, y, box):
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def match_text(page, raw_chars, stencils, doc, regions):
    """Match consecutive invisible glyphs to the immediately preceding stencil.

    Both draw order and geometry must agree. Mask-only pictures, separate text
    annotations and multicolor artwork retain their original paint.
    """
    hidden = {
        char.render_order: char
        for raw, char in zip(raw_chars, page.pdf_character, strict=True)
        if raw["payload"]["SourceGlyph"]["visibility"]["ca_zero"]
        and not char.vertical
        and char.render_order is not None
        and char.render_mode in (None, 0)
    }
    if not hidden:
        return
    colors = {}
    paired_boxes = []
    for form, xref in stencils:
        box = form.box
        if form.render_order is None:
            continue
        first = form.render_order + 1
        char = hidden.get(first)
        if char is None or char.xobj_id != form.xobj_id:
            continue
        size = char.pdf_style.font_size or 0
        matrix = form.pdf_matrix
        if (
            size <= 0
            or not 0 < box.y2 - box.y <= 3 * size
            or abs(char.box.x - box.x) > size / 2
            or matrix.a <= 0
            or matrix.d <= 0
            or abs(matrix.b) > 1e-5
            or abs(matrix.c) > 1e-5
        ):
            continue
        end = first
        while (char := hidden.get(end)) is not None and char.xobj_id == form.xobj_id:
            b = char.box
            if not _inside(
                (b.x + b.x2) / 2, (b.y + b.y2) / 2, (box.x, box.y, box.x2, box.y2)
            ):
                break
            end += 1
        if (
            end == first
            or end in hidden
            or any(
                not hidden[i].char_unicode or "(cid:" in hidden[i].char_unicode
                for i in range(first, end)
            )
        ):
            continue
        if box.x2 - box.x > 2 * (hidden[end - 1].box.x2 - hidden[first].box.x + size):
            continue
        if xref not in colors:
            colors[xref] = _solid_ink(doc, xref)
        if ink := colors[xref]:
            orders = tuple(
                i for i in range(first, end) if (hidden[i].char_unicode or "").strip()
            )
            if not orders:
                continue
            page.stencil_text_runs.append((form.render_order, orders, ink))
            paired_boxes.append((box.x, box.y, box.x2, box.y2))

    if paired_boxes and page.has_joined_stencil_images:
        page.stencil_image_orders = tuple(f.render_order for f, _ in stencils)
    # Image prep may have rediscovered the tail of a wider painted word. Its
    # synthetic OCR copies are Tr 3 and declared by the caller. The native
    # source above already supplies the complete word, including that tail.
    if regions and paired_boxes:
        last_source_order = max(
            max((item.render_order or 0 for item in page.pdf_form), default=0),
            max((item.render_order or 0 for item in page.pdf_curve), default=0),
            max(
                (c.render_order or 0 for c in page.pdf_character if c.render_mode != 3),
                default=0,
            ),
        )

        def duplicate(char):
            if char.render_mode != 3 or (char.render_order or 0) <= last_source_order:
                return False
            x, y = (char.box.x + char.box.x2) / 2, (char.box.y + char.box.y2) / 2
            return any(_inside(x, y, b) for b in regions) and any(
                _inside(x, y, b) for b in paired_boxes
            )

        page.pdf_character = [c for c in page.pdf_character if not duplicate(c)]


@dataclass
class _ParagraphPaint:
    paragraph: il.PdfParagraph
    source: str
    forms: set[int]
    inks: dict[str, Counter[str]]


def capture(document):
    """Identify stencils whose entire text belongs to one translatable paragraph."""
    plan = []
    for page in document.page:
        if not page.stencil_text_runs:
            continue
        source = {
            c.render_order: (p, c)
            for p in page.pdf_paragraph
            for c in iter_paragraph_characters(p)
            if c.render_order is not None
        }
        active = {f.render_order for f in page.pdf_form}
        paragraphs = {}
        for form_order, orders, ink in page.stencil_text_runs:
            first = orders[0]
            if form_order not in active or first not in source:
                continue
            paragraph = source[first][0]
            if not all(i in source and source[i][0] is paragraph for i in orders):
                continue
            key = id(paragraph)
            if key not in paragraphs:
                paragraphs[key] = _ParagraphPaint(
                    paragraph, paragraph.unicode, set(), {}
                )
            paint = paragraphs[key]
            paint.forms.add(form_order)
            for i in orders:
                style = source[i][1].pdf_style
                if style and style.graphic_state:
                    ops = style.graphic_state.passthrough_per_char_instruction
                    paint.inks.setdefault(ops, Counter())[ink] += 1
        plan.append((page, paragraphs.values()))
    return plan


def apply(plan):
    """Swap the source paint only after the translator has produced new text."""
    for page, paints in plan:
        removed = set()
        for paint in paints:
            paragraph = paint.paragraph
            if not paragraph.unicode or paragraph.unicode == paint.source:
                continue
            # Do not alter shared font/style instances used by another paragraph.
            translated = [
                comp.pdf_same_style_unicode_characters
                for comp in paragraph.pdf_paragraph_composition
                if comp.pdf_same_style_unicode_characters
                and comp.pdf_same_style_unicode_characters.unicode
            ]
            if not translated:
                continue
            holders = [paragraph, *iter_paragraph_characters(paragraph), *translated]
            for holder in holders:
                style = holder.pdf_style
                if style and style.graphic_state:
                    inks = paint.inks.get(
                        style.graphic_state.passthrough_per_char_instruction
                    )
                    if inks:
                        ink = inks.most_common(1)[0][0]
                        holder.pdf_style = replace(
                            style, graphic_state=il.GraphicState(ink)
                        )
            paragraph.replaced_stencil_text = True
            removed.update(paint.forms)
        if removed:
            page.pdf_form = [f for f in page.pdf_form if f.render_order not in removed]
            if page.stencil_image_orders:
                original = set(page.stencil_image_orders)
                page.has_joined_stencil_images = joined_fragments(
                    f for f in page.pdf_form if f.render_order in original
                )
