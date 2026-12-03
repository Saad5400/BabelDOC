"""PDF catalog preferences shared by RTL output writers."""


def set_reading_direction(doc, direction):
    """Preserve sibling preferences whether the dictionary is direct or indirect."""
    if direction not in ("/R2L", "/L2R"):
        raise ValueError(f"Invalid PDF reading direction: {direction}")
    catalog = doc.pdf_catalog()
    kind, value = doc.xref_get_key(catalog, "ViewerPreferences")
    if kind == "xref":
        prefs = int(value.split()[0])
        doc.xref_set_key(prefs, "Direction", direction)
    elif kind in ("dict", "null"):
        doc.xref_set_key(catalog, "ViewerPreferences/Direction", direction)
    else:
        doc.xref_set_key(catalog, "ViewerPreferences", f"<< /Direction {direction} >>")
