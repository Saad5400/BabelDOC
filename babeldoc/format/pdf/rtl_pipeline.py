"""Fork-specific translation and typesetting stages following the native PDF parser."""

import logging

import pyzstd

from babeldoc.const import close_process_pool
from babeldoc.format.pdf import rtl_background
from babeldoc.format.pdf import rtl_stencils
from babeldoc.format.pdf import rtl_underlines
from babeldoc.format.pdf.document_il.backend.pdf_creater import PDFCreater
from babeldoc.format.pdf.document_il.midend import translation_sidecar
from babeldoc.format.pdf.document_il.midend.add_debug_information import (
    AddDebugInformation,
)
from babeldoc.format.pdf.document_il.midend.automatic_term_extractor import (
    AutomaticTermExtractor,
)
from babeldoc.format.pdf.document_il.midend.detect_scanned_file import DetectScannedFile
from babeldoc.format.pdf.document_il.midend.il_translator import ILTranslator
from babeldoc.format.pdf.document_il.midend.il_translator_llm_only import (
    ILTranslatorLLMOnly,
)
from babeldoc.format.pdf.document_il.midend.layout_parser import LayoutParser
from babeldoc.format.pdf.document_il.midend.paragraph_finder import ParagraphFinder
from babeldoc.format.pdf.document_il.midend.styles_and_formulas import StylesAndFormulas
from babeldoc.format.pdf.document_il.midend.table_parser import TableParser
from babeldoc.format.pdf.document_il.midend.typesetting import Typesetting
from babeldoc.format.pdf.document_il.midend.typesetting import is_rtl_lang
from babeldoc.format.pdf.document_il.utils.fontmap import FontMapper
from babeldoc.format.pdf.document_il.xml_converter import XMLConverter
from babeldoc.format.pdf.high_level import _copy_both_mode_outputs
from babeldoc.format.pdf.high_level import translator_supports_llm

logger = logging.getLogger(__name__)


def translate_parsed(
    docs, translation_config, doc_pdf2zh, temp_pdf_path, mediabox_data
):
    translation_config.rtl_font_mapper = FontMapper(translation_config)
    try:
        return _translate(
            docs, translation_config, doc_pdf2zh, temp_pdf_path, mediabox_data
        )
    finally:
        del translation_config.rtl_font_mapper


def _translate(docs, translation_config, doc_pdf2zh, temp_pdf_path, mediabox_data):
    xml_converter = XMLConverter()

    def snapshot(stage, filename):
        if translation_config.debug:
            xml_converter.write_json(
                docs, translation_config.get_working_file_path(filename)
            )
        target = translation_config.get_stage_capture_file_path(stage)
        if target is not None:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(pyzstd.compress(xml_converter.to_json(docs).encode(), 1))

    if translation_config.only_parse_generate_pdf:
        logger.debug("only_parse_generate_pdf enabled, skipping translation processing")
        # Skip directly to PDF generation
        pdf_creater = PDFCreater(temp_pdf_path, docs, translation_config, mediabox_data)
        result = pdf_creater.write(translation_config)
        result.original_pdf_path = translation_config.input_file
        return result

    # 检测是否为扫描文件
    if translation_config.skip_scanned_detection:
        logger.debug("skipping scanned file detection")
    else:
        logger.debug("start detect scanned file")
        DetectScannedFile(translation_config).process(
            docs, temp_pdf_path, mediabox_data
        )
        logger.debug("finish detect scanned file")
        snapshot("scan", "detect_scanned_file.json")

    # Generate layouts for all pages
    logger.debug("start generating layouts")
    docs = LayoutParser(translation_config).process(docs, doc_pdf2zh)
    logger.debug("finish generating layouts")
    close_process_pool()
    snapshot("layout", "layout_generator.json")

    if translation_config.table_model:
        docs = TableParser(translation_config).process(docs, doc_pdf2zh)
        logger.debug("finish table parser")
        if translation_config.debug:
            xml_converter.write_json(
                docs,
                translation_config.get_working_file_path("table_parser.json"),
            )
    ParagraphFinder(translation_config).process(docs)
    logger.debug(f"finish paragraph finder from {temp_pdf_path}")
    snapshot("paragraph", "paragraph_finder.json")
    StylesAndFormulas(translation_config).process(docs)
    logger.debug(f"finish styles and formulas from {temp_pdf_path}")
    snapshot("styles", "styles_and_formulas.json")

    translate_engine = translation_config.translator
    term_extraction_engine = translation_config.get_term_extraction_translator()

    support_llm_translate = translator_supports_llm(translate_engine)
    support_llm_term_extraction = translator_supports_llm(term_extraction_engine)

    if support_llm_term_extraction and translation_config.auto_extract_glossary:
        AutomaticTermExtractor(term_extraction_engine, translation_config).procress(
            docs
        )

    # The SOURCE text, before ILTranslator overwrites paragraph.unicode with
    # the translation in place. Only collected when a sidecar was asked for.
    sidecar_sources = (
        translation_sidecar.snapshot_source(docs)
        if translation_config.translation_sidecar_path
        else None
    )

    underlines = []
    if not translation_config.skip_translation:
        if support_llm_translate:
            il_translator = ILTranslatorLLMOnly(translate_engine, translation_config)
        else:
            il_translator = ILTranslator(translate_engine, translation_config)

        stencil_paint = rtl_stencils.capture(docs)
        if is_rtl_lang(translation_config.lang_out):
            underlines = rtl_underlines.capture(docs, stencil_paint)
        il_translator.translate(docs)
        rtl_stencils.apply(stencil_paint)
        if is_rtl_lang(translation_config.lang_out):
            for page in docs.page:
                if not page.has_joined_stencil_images:
                    page.preserve_background_layout = rtl_background.needs_source_frame(
                        page, doc_pdf2zh[page.page_number]
                    )
        logger.debug(f"finish ILTranslator from {temp_pdf_path}")
    else:
        logger.info("skip ILTranslator")

    # THE window: paragraph.unicode is now the translation, and paragraph.box
    # is still the box in the ORIGINAL page — Typesetting below starts moving
    # and growing both. Writing the sidecar anywhere else would capture a
    # layout for text that no longer matches it.
    if translation_config.translation_sidecar_path:
        translation_sidecar.write_sidecar(
            docs,
            translation_config.translation_sidecar_path,
            lang_in=translation_config.lang_in,
            lang_out=translation_config.lang_out,
            sources=sidecar_sources,
        )

    snapshot("translation", "il_translated.json")

    if translation_config.debug:
        AddDebugInformation(translation_config).process(docs)
        xml_converter.write_json(
            docs,
            translation_config.get_working_file_path("add_debug_information.json"),
        )
    Typesetting(translation_config).typesetting_document(docs)
    rtl_underlines.apply(underlines, translation_config.rtl_font_mapper)
    logger.debug(f"finish typsetting from {temp_pdf_path}")
    snapshot("typesetting", "typsetting.json")

    pdf_creater = PDFCreater(temp_pdf_path, docs, translation_config, mediabox_data)
    result = pdf_creater.write(translation_config)
    _copy_both_mode_outputs(result, translation_config)
    result.original_pdf_path = translation_config.input_file
    return result
