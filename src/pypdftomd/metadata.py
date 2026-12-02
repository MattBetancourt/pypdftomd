"""Document metadata extraction, page range parsing, and structure assessment."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Literal, NotRequired, TypedDict

from pypdftomd.font_semantics import count_unresolved_glyph_blocks
from pypdftomd.fonts import page_type3_font_diagnostics
from pypdftomd.quality import is_tabular_page
from pypdftomd.stderr_warnings import emit_warning

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence
    from pathlib import Path

    from pypdf import PdfReader

    from pypdftomd.types import PageResult


logger = logging.getLogger(__name__)


class RoutingVerdict(TypedDict):
    """Document-level routing verdict from an extraction assessment."""

    verdict: Literal["text_based", "needs_ocr", "mixed"]
    pages_needing_ocr: list[int]
    confidence: float
    reasons: list[str]


class Assessment(TypedDict):
    """Document-level extraction assessment mapping per-signal page lists."""

    font_diagnostics_available: bool
    page_count: int
    legacy_dvi_dvips_indicators: list[str]
    type3_pages: list[int]
    unsafe_type3_pages: list[int]
    unmapped_glyph_pages: list[int]
    tabular_pages: list[int]
    tabular_pages_needing_visual_verification: list[int]
    image_only_pages: list[int]
    low_text_pages: list[int]
    assessment_failed_pages: list[int]
    type3_fonts: dict[str, Any]
    routing: NotRequired[RoutingVerdict]


def load_pdf_reader() -> type[PdfReader]:
    """Dynamically import and return pypdf.PdfReader, raising a clear error if missing."""
    try:
        from pypdf import PdfReader

        return PdfReader
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "PDF extraction requires pypdf (a core dependency of "
            "pypdftomd). Reinstall pypdftomd or install "
            "`pypdf` in your active environment."
        ) from exc


def format_pages(
    pages: Sequence[tuple[int, str] | PageResult], *, page_breaks: bool
) -> str:
    """Format extracted page content into a contiguous Markdown string.

    Page markers are 1-indexed HTML comments (``<!-- Page 1 -->`` is the
    first page), so an agent can map ``<!-- Page N -->`` markers and
    ``*_page_NNN_*`` fallback filenames back to the 1-indexed ``--pages``
    selector. Comments are invisible in rendered Markdown and — unlike the
    former ``# Page N`` headings — are not matched by the evaluator
    ``_HEADING_PATTERN`` (``^(#{1,6})\\s+``), so they add no spurious
    heading nodes to the heading tree.

    Args:
        pages: A list of tuples containing (page_number, extracted_text).
        page_breaks: If True, prepends each page's text with an HTML
            comment marker and separates pages with '---'. If False,
            concatenates raw text.
            Inline reliability markers (``extraction-warning``,
            ``extraction-confidence``, OCR provenance) are page text and
            survive in both modes.

    Returns:
        A Markdown-formatted string representing the extracted document text.
    """
    if page_breaks:
        formatted = [
            f"<!-- Page {page_number} -->\n\n{text.strip()}"
            for page_number, text in pages
        ]
        return "\n\n---\n\n".join(formatted).strip() + "\n"

    return "\n\n".join(text.strip() for _, text in pages).strip() + "\n"


def parse_page_range(value: str) -> list[int]:
    """Parse a 1-indexed page specification such as ``1-3,5``.

    Args:
        value: Comma-separated string of 1-indexed page numbers and/or ranges
            (e.g., '1-3,5,8-10').

    Returns:
        Sorted, deduplicated list of 1-indexed page numbers.

    Raises:
        ValueError: If the range format is invalid, empty, or contains
            non-positive integers or inverted ranges.
    """
    pages: set[int] = set()
    for segment in value.split(","):
        segment = segment.strip()
        if not segment:
            raise ValueError("Page ranges cannot contain empty entries.")
        if "-" in segment:
            start_text, end_text = segment.split("-", maxsplit=1)
            if not start_text.isdigit() or not end_text.isdigit():
                raise ValueError(f"Invalid page range: {segment!r}")
            start, end = int(start_text), int(end_text)
            if start < 1 or end < start:
                raise ValueError(f"Invalid page range: {segment!r}")
            pages.update(range(start, end + 1))
        elif segment.isdigit() and int(segment) >= 1:
            pages.add(int(segment))
        else:
            raise ValueError(f"Invalid page number: {segment!r}")
    return sorted(pages)


def selected_page_numbers(page_count: int, pages: str | None) -> list[int]:
    """Validate and return 1-indexed page numbers within the document bounds.

    Args:
        page_count: Total number of pages in the document.
        pages: Optional comma-separated page range string (e.g., '1-3,5'). If
            None, all pages from 1 to page_count are selected.

    Returns:
        List of 1-indexed page numbers to extract.

    Raises:
        ValueError: If the page specification is invalid or if any requested
            page number exceeds page_count.
    """
    selected = (
        list(range(1, page_count + 1)) if pages is None else parse_page_range(pages)
    )
    out_of_range = [page for page in selected if page > page_count]
    if out_of_range:
        raise ValueError(
            f"Requested page(s) {', '.join(map(str, out_of_range))} exceed the "
            f"document's {page_count} page(s)."
        )
    return selected


def legacy_dvi_dvips_indicators(metadata: dict[str, str]) -> list[str]:
    """Return conservative DVI/dvips provenance clues from PDF metadata."""
    normalized = {str(key).lower(): str(value) for key, value in metadata.items()}
    indicators: list[str] = []
    title = normalized.get("title", "")
    creator = normalized.get("creator", "")
    producer = normalized.get("producer", "")
    if title.lower().endswith(".dvi"):
        indicators.append(f"title identifies a DVI artifact: {title}")
    if "dvips" in creator.lower():
        indicators.append(f"creator identifies dvips: {creator}")
    producer_lower = producer.lower()
    for clue in ("dvips", "ghostscript", "miktex"):
        if clue in producer_lower:
            indicators.append(f"producer identifies {clue}: {producer}")
    return indicators


def build_extraction_assessment(document: Any, metadata: dict[str, str]) -> Assessment:
    """Summarize local font, tabular layout, and provenance risks without inferring a font map.

    Args:
        document: Open PyMuPDF (fitz) or pypdf document instance to inspect.
        metadata: Mapping of extracted PDF metadata keys and values.

    Returns:
        A dictionary of extraction assessment keys (all page lists are
        1-indexed):
            - 'font_diagnostics_available': True if PyMuPDF font inspection ran.
            - 'legacy_dvi_dvips_indicators': Conservative DVI/dvips provenance clues.
            - 'type3_pages': Pages containing Type 3 fonts.
            - 'unsafe_type3_pages': Pages with Type 3 fonts lacking ToUnicode maps.
            - 'unmapped_glyph_pages': Pages whose extraction warns about
              unmapped glyphs (rendered-glyph evidence, as in extraction).
            - 'tabular_pages': Pages classified as tabular columnar layout.
            - 'tabular_pages_needing_visual_verification': Tabular pages to eyeball
              against a render (eyeball, not OCR — never in the routing set).
            - 'image_only_pages': Zero embedded chars but raster images present.
            - 'low_text_pages': Fewer than 50 embedded chars (photo/caption pages).
            - 'assessment_failed_pages': Pages whose inspection raised; routed to
              OCR conservatively.
            - 'type3_fonts': Mapping of font XREFs to diagnostic dicts.
            - 'routing': The advisory :func:`classify_pdf` verdict. Advisory:
              extraction never auto-routes on it, and a ``text_based`` verdict
              never proves equations safe (deterministically-wrong glyph maps
              carry no markers — render-verify math).
    """

    type3_fonts: dict[str, dict[str, Any]] = {}
    type3_pages: list[int] = []
    unsafe_type3_pages: list[int] = []
    tabular_pages: list[int] = []
    tabular_pages_needing_visual_verification: list[int] = []
    image_only_pages: list[int] = []
    low_text_pages: list[int] = []
    blank_pages: list[int] = []  # internal: feeds the verdict, not returned
    assessment_failed_pages: list[int] = []
    unmapped_glyph_pages: list[int] = []
    page_count = 0
    for page_number, page in enumerate(document, start=1):
        page_count = page_number
        try:
            diagnostics = page_type3_font_diagnostics(page, document)
            if diagnostics:
                type3_pages.append(page_number)
                if any(not font["has_to_unicode"] for font in diagnostics):
                    unsafe_type3_pages.append(page_number)
                for font in diagnostics:
                    type3_fonts.setdefault(str(font["xref"]), font)

            page_text = page.get_text("text") or ""
            clean_text = page_text.strip()
            char_count = len(clean_text)

            images: list[Any] = []
            image_info_failed = False
            if hasattr(page, "get_image_info"):
                try:
                    images = page.get_image_info(xrefs=True)
                except Exception as exc:
                    image_info_failed = True
                    emit_warning(
                        logger,
                        f"[extract_pdf_text] Image inspection failed for page "
                        f"{page_number}: {type(exc).__name__}: {exc}",
                    )
            elif hasattr(page, "get_images"):
                try:
                    images = page.get_images()
                except Exception as exc:
                    image_info_failed = True
                    emit_warning(
                        logger,
                        f"[extract_pdf_text] Image inspection failed for page "
                        f"{page_number}: {type(exc).__name__}: {exc}",
                    )

            if image_info_failed:
                assessment_failed_pages.append(page_number)

            has_images = len(images) > 0

            if char_count == 0 and has_images:
                image_only_pages.append(page_number)
            elif 0 < char_count < 50:
                low_text_pages.append(page_number)
            elif char_count == 0 and not has_images and not image_info_failed:
                blank_pages.append(page_number)

            blocks = page.get_text("blocks") or []
            line_bboxes = [(b[0], b[1], b[2], b[3]) for b in blocks if len(b) >= 4]
            if is_tabular_page(page_text, line_bboxes):
                tabular_pages.append(page_number)
                tabular_pages_needing_visual_verification.append(page_number)
            # Unmapped-glyph scan: explicit flags=0 disables MuPDF's default
            # suppression of unmapped glyphs, surfacing them as U+FFFD. The
            # core embedded path's TEXT_PRESERVE_IMAGES adds only image
            # blocks, so both see the same characters; the default
            # get_text("text") above cannot see them. The page is flagged
            # exactly when extraction would warn: the same rendered-glyph
            # evidence decides, and only pages with a suspect character
            # run the device pass.
            try:
                raw_dict = page.get_text("dict", flags=0) or {}
            except TypeError:
                raw_dict = {}
            if count_unresolved_glyph_blocks(
                page, document, raw_dict.get("blocks") or []
            ):
                unmapped_glyph_pages.append(page_number)
        except Exception as exc:
            assessment_failed_pages.append(page_number)
            emit_warning(
                logger,
                f"[extract_pdf_text] Assessment failed for page {page_number}: "
                f"{type(exc).__name__}: {exc}",
            )

    assessment: Assessment = {
        "font_diagnostics_available": True,
        "page_count": page_count,
        "legacy_dvi_dvips_indicators": legacy_dvi_dvips_indicators(metadata),
        "type3_pages": type3_pages,
        "unsafe_type3_pages": unsafe_type3_pages,
        "unmapped_glyph_pages": unmapped_glyph_pages,
        "tabular_pages": tabular_pages,
        "tabular_pages_needing_visual_verification": tabular_pages_needing_visual_verification,
        "image_only_pages": image_only_pages,
        "low_text_pages": low_text_pages,
        "assessment_failed_pages": assessment_failed_pages,
        "type3_fonts": type3_fonts,
    }
    assessment["routing"] = classify_pdf(assessment, blank_pages=blank_pages)
    return assessment


def classify_pdf(
    assessment: Assessment | dict[str, Any], *, blank_pages: Collection[int] = ()
) -> RoutingVerdict:
    """Return a single routing verdict from an extraction assessment.

    Collapses the per-signal page lists into one document-level verdict an
    orchestrator can act on without interpreting individual lists:
    ``text_based`` (extract natively), ``needs_ocr`` (route listed pages
    to OCR), or ``mixed`` (native text plus OCR pages). ``reasons`` names
    the signals behind the verdict so callers can explain the routing
    decision. Only OCR-driving signals feed ``pages_needing_ocr``
    (``image_only_pages``, ``unsafe_type3_pages``,
    ``unmapped_glyph_pages``, ``low_text_pages``,
    ``assessment_failed_pages``); ``tabular_pages_needing_visual_verification``
    only appends a reason on an otherwise ``text_based`` verdict.

    A blank page (``blank_pages``: neither text nor images, found by
    successful inspection) is left out
    of the verdict: it is not flagged and does not count as a page, so an
    image-only scan with a blank back page is ``needs_ocr``, not
    ``mixed``. A page also flagged by an OCR signal is not blank. A
    document of only blank pages is ``text_based``.

    ``confidence`` is 1.0 when the verdict is unanimous: either every
    page is clean (``text_based``) or every page needs OCR
    (``needs_ocr``). For ``mixed`` it is the share of clean pages among
    the non-blank pages,
    ``round(1.0 - len(pages_needing_ocr) / verdict_pages, 2)``.

    Args:
        assessment: Mapping with the page lists produced by
            :func:`build_extraction_assessment` (missing keys default
            to empty).
        blank_pages: 1-indexed pages with neither text nor images, left
            out of the verdict. Not part of the assessment mapping.

    Returns:
        dict[str, Any]: Mapping with ``verdict`` (``text_based``,
        ``needs_ocr``, or ``mixed``), ``pages_needing_ocr`` (sorted
        1-indexed page numbers), ``confidence`` (0.0–1.0), and
        ``reasons`` (signal names driving the verdict).
    """
    ocr_pages: set[int] = set()
    reasons: list[str] = []
    for key in (
        "image_only_pages",
        "unsafe_type3_pages",
        "unmapped_glyph_pages",
        "low_text_pages",
        "assessment_failed_pages",
    ):
        flagged = assessment.get(key) or []
        if flagged:
            ocr_pages.update(flagged)
            reasons.append(key)
    flagged_tabular = assessment.get("tabular_pages_needing_visual_verification") or []
    blank = set(blank_pages) - ocr_pages
    total_pages = (assessment.get("page_count", 0) or 0) - len(blank)
    pages_needing_ocr = sorted(ocr_pages)
    if not pages_needing_ocr:
        verdict = "text_based"
        confidence = 1.0
    elif total_pages and len(pages_needing_ocr) >= total_pages:
        verdict = "needs_ocr"
        confidence = 1.0
    else:
        verdict = "mixed"
        ocr_share = len(pages_needing_ocr) / total_pages if total_pages else 1.0
        confidence = round(1.0 - ocr_share, 2)
    if flagged_tabular and verdict == "text_based":
        reasons.append("tabular_pages_needing_visual_verification")
    return {
        "verdict": verdict,
        "pages_needing_ocr": pages_needing_ocr,
        "confidence": confidence,
        "reasons": reasons,
    }


def require_unlocked_pdf(pdf_path: Path, metadata: dict[str, Any]) -> None:
    """Refuse a PDF whose content is locked behind a user password.

    Args:
        pdf_path: The document, named in the error message.
        metadata: A ``get_pdf_metadata`` result (``assess=False`` suffices).

    Raises:
        RuntimeError: If the page count is unavailable or ``needs_password``.
    """
    if metadata["page_count"] is None or metadata["needs_password"]:
        raise RuntimeError(f"PDF is password-protected: {pdf_path}. Decrypt it first.")


def get_pdf_metadata(pdf_path: Path, *, assess: bool = True) -> dict[str, Any]:
    """Extract metadata and extraction assessment from a PDF file.

    Uses PyMuPDF when available. When it is missing/unusable the pypdf
    fallback reports ``font_diagnostics_available`` False with empty font
    and layout signal lists (no Type3/tabular/unmapped data — routing is
    font-blind), but still includes the ``routing`` verdict key so
    ``--analyze``/``--metadata`` callers never hit a ``KeyError``.

    Encryption is reported without raising on either parser path.
    ``is_encrypted`` is True whenever the file uses PDF encryption;
    ``needs_password`` is True only when the content is locked behind a
    user password. Owner-password-only (permissions) PDFs open without a
    password, so they report ``needs_password`` False, are fully assessed,
    and extract normally. A locked PDF reports ``page_count`` when the
    parser can determine it, or None on the pypdf fallback. Its
    ``metadata`` is empty and ``extraction_assessment`` is None: the
    assessment needs decrypted pages, so it is skipped rather than guessed.

    Args:
        pdf_path: Path to the PDF file.
        assess: If True (the default), build the full advisory extraction
            assessment. If False, take the lightweight page-count/header
            path used by extraction startup: the dict carries only
            ``path``, ``file_size_bytes``, ``page_count``, ``is_encrypted``,
            and ``needs_password`` (no ``metadata``/``extraction_assessment``
            keys) and the per-page advisory assessment is never built, so
            extraction requests make zero advisory-assessment calls.

    Returns:
        A dict with 'path', 'file_size_bytes', 'page_count',
        'is_encrypted', 'needs_password', 'metadata'
        (author/title/creator/producer), and 'extraction_assessment'
        (None when 'needs_password' is True). Callers MUST check
        'needs_password' first: locked documents raise ``RuntimeError``
        from the extraction entry points — decrypt before extracting.
        With ``assess=False`` the dict carries only 'path',
        'file_size_bytes', 'page_count', 'is_encrypted', and
        'needs_password'. The page count is None when it cannot be read
        without the password, rather than a fabricated zero.
    """
    file_size = pdf_path.stat().st_size if pdf_path.exists() else 0
    try:
        import pymupdf as fitz  # pymupdf is canonical; fitz is the deprecated alias

        with fitz.open(str(pdf_path)) as doc:
            # PyMuPDF keeps ``is_encrypted`` True only while the document is
            # still locked; owner-only files auto-authenticate with the empty
            # user password and expose their scheme in metadata instead.
            needs_password = bool(doc.is_encrypted)
            raw_metadata = {} if needs_password else (doc.metadata or {})
            is_encrypted = needs_password or bool(raw_metadata.get("encryption"))
            header = {
                "path": str(pdf_path),
                "file_size_bytes": file_size,
                "page_count": len(doc),
                "is_encrypted": is_encrypted,
                "needs_password": needs_password,
            }
            if not assess:
                # Lightweight extraction startup: header/page-count
                # fields only; the advisory assessment is never built.
                return header
            metadata = {
                str(key): str(value)
                for key, value in raw_metadata.items()
                if value is not None and value != ""
            }
            return {
                **header,
                "metadata": metadata,
                "extraction_assessment": (
                    None
                    if needs_password
                    else build_extraction_assessment(doc, metadata)
                ),
            }
    except (ImportError, RuntimeError, FileNotFoundError) as exc:
        emit_warning(
            logger,
            f"[extract_pdf_text] fitz metadata extraction unavailable/failed "
            f"({type(exc).__name__}: {exc}); falling back to pypdf.",
        )
        reader_cls = load_pdf_reader()
        from pypdf.errors import FileNotDecryptedError

        with open(pdf_path, "rb") as f:
            reader = reader_cls(f)
            page_count: int | None
            needs_password = False
            try:
                # pypdf transparently tries the empty user password, so
                # owner-only files are readable here; locked ones are not.
                page_count = len(reader.pages)
            except FileNotDecryptedError:
                page_count = None
                needs_password = True
            header = {
                "path": str(pdf_path),
                "file_size_bytes": file_size,
                "page_count": page_count,
                "is_encrypted": bool(reader.is_encrypted),
                "needs_password": needs_password,
            }
            if not assess:
                # Lightweight extraction startup on the pypdf fallback:
                # page count only; no metadata or assessment work.
                return header
            if page_count is None:
                return {**header, "metadata": {}, "extraction_assessment": None}
            raw_metadata = reader.metadata or {}
            metadata = {
                str(key).lstrip("/"): str(value)
                for key, value in raw_metadata.items()
                if value is not None and value != ""
            }
            assessment: Assessment = {
                "font_diagnostics_available": False,
                "page_count": page_count,
                "legacy_dvi_dvips_indicators": legacy_dvi_dvips_indicators(metadata),
                "type3_pages": [],
                "unsafe_type3_pages": [],
                "unmapped_glyph_pages": [],
                "tabular_pages": [],
                "tabular_pages_needing_visual_verification": [],
                "image_only_pages": [],
                "low_text_pages": [],
                "assessment_failed_pages": [],
                "type3_fonts": {},
            }
            # Keep the routing key present so --analyze/--metadata callers
            # never KeyError on the pypdf path; the verdict is font-blind.
            assessment["routing"] = classify_pdf(assessment)
            return {
                **header,
                "metadata": metadata,
                "extraction_assessment": assessment,
            }


def has_extracted_content(text: str) -> bool:
    """Return True if the extraction result string contains non-trivial text content."""
    return any(
        line.strip()
        and not line.startswith("# Page")
        and line != "---"
        and not line.startswith("<!--")
        and not line.startswith("![Visual fallback")
        for line in text.splitlines()
    )


__all__ = [
    "Assessment",
    "RoutingVerdict",
    "load_pdf_reader",
    "format_pages",
    "parse_page_range",
    "selected_page_numbers",
    "require_unlocked_pdf",
    "legacy_dvi_dvips_indicators",
    "build_extraction_assessment",
    "classify_pdf",
    "get_pdf_metadata",
    "has_extracted_content",
]
