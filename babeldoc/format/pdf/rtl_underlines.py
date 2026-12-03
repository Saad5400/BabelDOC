"""Reflow verified source underlines with the text they decorate."""

import logging
from bisect import bisect_left
from bisect import bisect_right
from dataclasses import dataclass
from statistics import median

import freetype
from rtree.index import Index

from babeldoc.format.pdf.document_il import il_version_1 as il
from babeldoc.format.pdf.document_il.utils.layout_helper import (
    iter_paragraph_characters,
)
from babeldoc.format.pdf.document_il.utils.style_helper import BLACK

logger = logging.getLogger(__name__)


@dataclass
class _Underline:
    paragraph: il.PdfParagraph
    source: str
    rules: list


def _source_underline(page, paragraph):
    """Match a thin rule directly below a single painted heading, not a page divider."""
    box = paragraph.box
    size = paragraph.pdf_style.font_size if paragraph.pdf_style else 0
    if (
        paragraph.layout_label != "title"
        or not size
        or not box
        or box.y2 - box.y > 1.6 * size
    ):
        return None
    candidates = []
    width = box.x2 - box.x
    for curve in page.pdf_curve:
        b = curve.box
        if (
            b
            and curve.xobj_id == paragraph.xobj_id
            and 0 < b.y2 - b.y <= 0.08 * size
            and abs(b.y2 - box.y) <= 0.18 * size
            and abs(b.x - box.x) <= 0.18 * size
            and 0.75 * width <= b.x2 - b.x <= 1.6 * width
        ):
            candidates.append(curve)
    return candidates[0] if len(candidates) == 1 else None


def _ink_extent(chars, font_mapper, faces, *, allow_source=False):
    left, right, bottom = float("inf"), -float("inf"), float("inf")
    for char in chars:
        if (
            not char.box
            or not char.pdf_style
            or not char.pdf_style.font_size
            or char.vertical
        ):
            return None
        path = font_mapper.fontid2fontpath.get(char.pdf_style.font_id)
        if path is None or char.pdf_character_id is None:
            box = char.visual_bbox.box if char.visual_bbox else None
            if not allow_source:
                return None
            if box is None:
                box = char.box
                bottom = min(bottom, box.y - 0.25 * char.pdf_style.font_size)
            left, right, bottom = (
                min(left, box.x),
                max(right, box.x2),
                min(bottom, box.y),
            )
            continue
        try:
            if path not in faces:
                faces[path] = freetype.Face(str(path))
            face = faces[path]
            face.load_glyph(char.pdf_character_id, freetype.FT_LOAD_NO_SCALE)
        except (freetype.FT_Exception, OSError):
            logger.debug("Cannot measure underline glyph in %s", path, exc_info=True)
            return None
        if not face.units_per_EM:
            return None
        metrics = face.glyph.metrics
        scale = char.pdf_style.font_size / face.units_per_EM
        x = char.box.x + metrics.horiBearingX * scale
        left, right = min(left, x), max(right, x + metrics.width * scale)
        bottom = min(
            bottom, char.box.y + (metrics.horiBearingY - metrics.height) * scale
        )
    return left, right, bottom


def _lines(paragraph):
    chars = [
        c
        for c in iter_paragraph_characters(paragraph)
        if c.box
        and c.pdf_style
        and c.pdf_style.font_size
        and (c.char_unicode or "").strip()
        and c.char_unicode not in "•▪◦●"
    ]
    if any(c.vertical for c in chars):
        return []
    rows = []
    for char in sorted(chars, key=lambda c: -c.box.y):
        if not rows or rows[-1][0].box.y - char.box.y > char.pdf_style.font_size * 0.2:
            rows.append([])
        rows[-1].append(char)
    for row in rows:
        row.sort(key=lambda c: c.box.x)
    return rows


def _line_rules(line, curves, heights):
    em = median(c.pdf_style.font_size for c in line)
    baseline = median(c.box.y for c in line)
    left = min(c.box.x for c in line)
    right = max(c.box.x2 for c in line)
    tolerance = 0.32 * em
    nearby = curves[
        bisect_left(heights, baseline - 0.24 * em) : bisect_right(
            heights, baseline + 0.02 * em
        )
    ]
    candidates = sorted(
        (
            c
            for c in nearby
            if c.box.y2 - c.box.y <= 0.12 * em
            and c.box.x >= left - tolerance
            and c.box.x2 <= right + tolerance
        ),
        key=lambda c: c.box.x,
    )
    # A grid edge or isolated emphasis under a few words is not an underline
    # of the whole line. Require both text edges and continuous interior coverage.
    end = left
    for c in candidates:
        if c.box.x > end + tolerance:
            return []
        end = max(end, c.box.x2)
    return candidates if end >= right - tolerance else []


def capture(document, stencil_plan=()):
    painted_titles = {
        id(paint.paragraph)
        for _, paints in stencil_plan
        for paint in paints
        if paint.paragraph.layout_label == "title"
    }
    plan = []
    for page in document.page:
        by_scope = {}
        candidates = list(page.pdf_curve)
        for paragraph in page.pdf_paragraph:
            for comp in paragraph.pdf_paragraph_composition:
                if comp.pdf_formula:
                    candidates.extend(comp.pdf_formula.pdf_curve)
        verticals = {}
        for i, c in enumerate(candidates):
            b = c.box
            if b is not None and 0 <= b.x2 - b.x < (b.y2 - b.y) / 4:
                if c.xobj_id not in verticals:
                    verticals[c.xobj_id] = Index()
                verticals[c.xobj_id].insert(i, (b.x - 1, b.y - 1, b.x2 + 1, b.y2 + 1))
        for c in candidates:
            b = c.box
            if b is None or not 0 < b.y2 - b.y < (b.x2 - b.x) / 4:
                continue
            # Preserve borders even when the text happens to fill the cell.
            edges = verticals.get(c.xobj_id)
            if edges is not None and any(
                edges.count((x, b.y2, x, b.y2)) for x in (b.x, b.x2)
            ):
                continue
            by_scope.setdefault(c.xobj_id, []).append(c)
        if not by_scope:
            continue
        for curves in by_scope.values():
            curves.sort(key=lambda c: c.box.y2)
        heights = {
            scope: [c.box.y2 for c in curves] for scope, curves in by_scope.items()
        }
        annotations = []
        claimed = set()
        ambiguous = set()
        for p in page.pdf_paragraph:
            if p.xobj_id not in by_scope or not p.unicode:
                continue
            matched = []
            title_rule = _source_underline(page, p) if id(p) in painted_titles else None
            if title_rule is not None:
                matched = [title_rule]
            else:
                for line in _lines(p):
                    rules = _line_rules(line, by_scope[p.xobj_id], heights[p.xobj_id])
                    if not rules:
                        matched = []
                        break
                    matched.extend(rules)
            if matched:
                ids = {id(c) for c in matched}
                ambiguous.update(ids & claimed)
                claimed.update(ids)
                annotations.append(_Underline(p, p.unicode, matched))
        plan.append(
            (
                page,
                [
                    u
                    for u in annotations
                    if not any(id(c) in ambiguous for c in u.rules)
                ],
            )
        )
    return plan


def _text_runs(row):
    runs = []
    for c in row:
        state = c.pdf_style.graphic_state
        if not runs or runs[-1][-1].pdf_style.graphic_state != state:
            runs.append([])
        runs[-1].append(c)
    return runs


def apply(plan, font_mapper):
    faces = {}
    for page, annotations in plan:
        removed = set()
        removed_orders = set()
        new_curves = []
        for u in annotations:
            p = u.paragraph
            if not p.unicode or p.unicode == u.source:
                continue
            thickness = median(c.box.y2 - c.box.y for c in u.rules)
            replacement = []
            for row in _lines(p):
                extent = _ink_extent(row, font_mapper, faces, allow_source=True)
                if not extent:
                    replacement = []
                    break
                y = (
                    extent[2]
                    - max(0.35, 0.04 * min(c.pdf_style.font_size for c in row))
                    - thickness
                )
                for run in _text_runs(row):
                    left = min(c.box.x for c in run)
                    right = max(c.box.x2 for c in run)
                    state = run[0].pdf_style.graphic_state
                    replacement.append(
                        il.PdfCurve(
                            box=il.Box(left, y, right, y + thickness),
                            xobj_id=p.xobj_id,
                            render_order=p.render_order,
                            graphic_state=state
                            if state
                            and state.passthrough_per_char_instruction is not None
                            else BLACK,
                            pdf_original_path_primitive=il.PdfOriginalPathPrimitive(
                                op="re", args=[left, y, right - left, thickness]
                            ),
                            fill_background=True,
                            debug_info=True,
                        )
                    )
            if replacement:
                removed.update(id(c) for c in u.rules)
                removed_orders.update(
                    (c.xobj_id, c.render_order)
                    for c in u.rules
                    if c.render_order is not None
                )
                new_curves.extend(replacement)
        if removed:

            def keep(curve, ids=removed, orders=removed_orders):
                return (
                    id(curve) not in ids
                    and (curve.xobj_id, curve.render_order) not in orders
                )

            page.pdf_curve = [c for c in page.pdf_curve if keep(c)] + new_curves
            for paragraph in page.pdf_paragraph:
                for comp in paragraph.pdf_paragraph_composition:
                    if comp.pdf_formula:
                        comp.pdf_formula.pdf_curve = [
                            c for c in comp.pdf_formula.pdf_curve if keep(c)
                        ]
