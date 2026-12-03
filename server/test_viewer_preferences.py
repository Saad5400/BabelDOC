import pymupdf
import pytest
from babeldoc.format.pdf.viewer_preferences import set_reading_direction


@pytest.mark.parametrize("indirect", [True, False])
def test_set_direction_preserves_other_viewer_preferences(indirect):
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((30, 50), "Unchanged page contents")
        catalog = doc.pdf_catalog()
        prefs = "<</HideToolbar true /Direction /L2R /PrintScaling /None>>"
        if indirect:
            obj = doc.get_new_xref()
            doc.update_object(obj, prefs)
            doc.xref_set_key(catalog, "ViewerPreferences", f"{obj} 0 R")
        else:
            doc.xref_set_key(catalog, "ViewerPreferences", prefs)
        before = page.get_pixmap().samples
        set_reading_direction(doc, "/R2L")
        with pymupdf.open(stream=doc.tobytes(), filetype="pdf") as reopen:
            cat = reopen.pdf_catalog()
            assert reopen.xref_get_key(cat, "ViewerPreferences/Direction") == (
                "name",
                "/R2L",
            )
            assert reopen.xref_get_key(cat, "ViewerPreferences/HideToolbar") == (
                "bool",
                "true",
            )
            assert reopen.xref_get_key(cat, "ViewerPreferences/PrintScaling") == (
                "name",
                "/None",
            )
            assert reopen[0].get_pixmap().samples == before
