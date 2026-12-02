"""OCR recognition workflows: Tesseract and RapidOCR backends, page rasterization, and visual fallback generation."""

from __future__ import annotations

import logging
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from pypdftomd.artefacts import discard_new_artefacts_on_error
from pypdftomd.concurrency import parallel_process_pages
from pypdftomd.markers import (
    EMPTY_OCR_MARKER,
    LOW_CONFIDENCE_MARKER_WITH_IMAGE_TEMPLATE,
    LOW_CONFIDENCE_MARKER_WITHOUT_IMAGE_TEMPLATE,
    OCR_BACKEND_UNAVAILABLE_WARNING,
    OCR_PAGE_RENDER_FAILED_WARNING,
    OCR_TIMEOUT_WARNING,
    TYPE3_FONT_WARNING,
    UNMAPPED_GLYPH_WARNING,
    neutralise_marker_lookalikes,
)
from pypdftomd.metadata import (
    format_pages,
    get_pdf_metadata,
    require_unlocked_pdf,
)
from pypdftomd.quality import is_text_corrupted
from pypdftomd.stderr_warnings import emit_warning
from pypdftomd.table_format import source_qualified_name
from pypdftomd.tesseract import (
    probe_ocr_backend,
    tesseract_exception_types,
    tesseract_orientation,
    tesseract_recognition,
)
from pypdftomd.types import (
    PageResult,
    require_positive_int,
    require_positive_int_dpi,
)

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)


OCR_PROVENANCE = "<!-- extraction: local-ocr -->"
OCR_DPI = 300
DEFAULT_OCR_TIMEOUT = 60
DEFAULT_TESSERACT_CONFIG = "--dpi {dpi} --psm 4 -c preserve_interword_spaces=1"
PSM_RETRY_CONFIGS = (
    "--dpi {dpi} --psm 6 -c preserve_interword_spaces=1",
    "--dpi {dpi} --psm 11 -c preserve_interword_spaces=1",
)


def _render_page_for_ocr(
    page: Any,
    matrix: Any = None,
    *,
    ocr_dpi: int = OCR_DPI,
    colorspace: Any = None,
) -> tuple[Any, Any]:
    """Render a PDF page to a Pixmap and convert it to a grayscale PIL Image."""
    from PIL import Image

    if matrix is None:
        try:
            import pymupdf as fitz
        except ModuleNotFoundError:
            import fitz
        matrix = fitz.Matrix(ocr_dpi / 72, ocr_dpi / 72)

    pixmap_kwargs: dict[str, Any] = {"matrix": matrix, "alpha": False}
    if colorspace is not None:
        pixmap_kwargs["colorspace"] = colorspace
    else:
        try:
            import pymupdf as _fitz

            if isinstance(matrix, _fitz.Matrix):
                gray = getattr(_fitz, "csGRAY", None)
                if gray is not None:
                    pixmap_kwargs["colorspace"] = gray
        except Exception:
            pass

    pix = page.get_pixmap(**pixmap_kwargs)
    try:
        mode = "L" if getattr(pix, "n", 3) == 1 else "RGB"
        raw_image = Image.frombytes(mode, (pix.width, pix.height), pix.samples)
    except Exception:
        raw_image = Image.open(BytesIO(pix.tobytes("png")))

    image = (
        raw_image.convert("L")
        if isinstance(raw_image, Image.Image) and raw_image.mode != "L"
        else raw_image
    )
    return pix, image


def _page_render_failure_types(fitz: Any) -> tuple[type[Exception], ...]:
    """Return MuPDF errors meaning the document cannot supply a page for OCR.

    Damaged or unsupported page data, decoder failures, resource limits, and OS
    read failures degrade only that page. MuPDF argument errors (caller bugs)
    and Python exceptions are not included and still propagate.
    """
    mupdf = fitz.mupdf
    return (
        mupdf.FzErrorFormat,
        mupdf.FzErrorSyntax,
        mupdf.FzErrorUnsupported,
        mupdf.FzErrorLibrary,
        mupdf.FzErrorLimit,
        mupdf.FzErrorGeneric,
        mupdf.FzErrorSystem,
    )


def _unrenderable_page_result(page_number: int, exc: Exception) -> PageResult:
    """Mark a page MuPDF could not load or render with the OCR failure warning."""
    emit_warning(
        logger, f"Warning: OCR could not load or render page {page_number}: {exc}"
    )
    return PageResult(
        page_number,
        OCR_PAGE_RENDER_FAILED_WARNING.format(page_number=page_number),
    )


def _execute_osd_rotation(
    image: Any,
    state: tuple[str, float, int, bool],
    *,
    recognize_fn: Callable[[Any], tuple[str, float, int, bool]],
    better_fn: Callable[[str, float, int, bool], bool],
    failure_types: tuple[type[BaseException], ...],
    ocr_timeout: int = DEFAULT_OCR_TIMEOUT,
) -> tuple[Any, tuple[str, float, int, bool], Any]:
    """Attempt OSD rotation-deskew (90/180/270°) with timeout.

    The OSD call runs the same resolved command as recognition, per call,
    without changing pytesseract's module-global command. Tesseract
    recognition failures (``failure_types``), a command that cannot be found or
    started, and unparsable OSD output are skipped; other Python and argument
    errors propagate (OCR-6).
    """
    adopted: Any = None
    try:
        osd = tesseract_orientation(image, timeout=ocr_timeout)
    except (*failure_types, OSError) as exc:
        logger.debug("OSD rotation attempt failed: %s", exc)
        return image, state, adopted
    try:
        rotate_angle = 0
        for line in osd.splitlines():
            if "Rotate:" in line:
                rotate_angle = int(line.split(":")[1].strip())
                break
    except (ValueError, TypeError) as exc:
        logger.debug("Unparsable OSD output skipped: %s", exc)
        return image, state, adopted
    if rotate_angle in (90, 180, 270):
        rotated_img = image.rotate(360 - rotate_angle, expand=True)
        try:
            cand = recognize_fn(rotated_img)
            if better_fn(*cand):
                state = cand
                old_image, image, rotated_img = image, rotated_img, None
                adopted = image
                old_image.close()
        except failure_types as exc:
            logger.debug("OSD rotation attempt failed: %s", exc)
        finally:
            if rotated_img is not None:
                rotated_img.close()
    return image, state, adopted


def _assemble_ocr_page_result(
    doc: Any,
    page: Any,
    page_number: int,
    pix: Any,
    state: tuple[str, float, int, bool],
    ocr_failed: bool,
    provenance_tag: str,
    fallback_filename: str,
    images_output: Path | None,
    fallback_dir: Path | None,
    output_file: Path | None,
    pdf_path: Path | None = None,
) -> PageResult:
    """Assemble OCR Markdown and retain the provenance of its embedded image links."""
    from pypdftomd.rendering import (
        extract_page_images,
        write_ocr_page_visual_fallback,
    )

    ocr_text, mean_conf, word_count, conf_measured = state
    page_parts: list[str] = []
    if not ocr_text:
        marker = (
            OCR_TIMEOUT_WARNING.format(page_number=page_number)
            if ocr_failed
            else EMPTY_OCR_MARKER
        )
        page_parts.append(marker)
    else:
        page_parts.append(provenance_tag)
        low_conf = conf_measured and mean_conf < 60.0
        if low_conf or word_count < 5 or is_text_corrupted(ocr_text):
            conf_val = int(round(mean_conf))
            template = (
                LOW_CONFIDENCE_MARKER_WITH_IMAGE_TEMPLATE
                if fallback_dir is not None
                else LOW_CONFIDENCE_MARKER_WITHOUT_IMAGE_TEMPLATE
            )
            page_parts.append(
                template.format(conf_val=conf_val, fallback_filename=fallback_filename)
            )
        page_parts.append(neutralise_marker_lookalikes(ocr_text))

    image_references = (
        extract_page_images(
            doc, page, page_number, images_output, output_file, pdf_path
        )
        if images_output
        else []
    )
    page_parts.extend(image_references)

    if fallback_dir is not None:
        visual_fallback = write_ocr_page_visual_fallback(
            pix,
            page_number,
            fallback_dir,
            output_file,
            fallback_stem=fallback_filename.removesuffix(".png"),
        )
        if visual_fallback:
            page_parts.append(visual_fallback)

    return PageResult(
        page_number,
        "\n\n".join(page_parts),
        _image_references=tuple(image_references),
    )


def _better_ocr_state(
    state: tuple[str, float, int, bool],
    r_text: str,
    r_conf: float,
    r_words: int,
    r_measured: bool,
) -> bool:
    if not r_text:
        return False
    ocr_text, mean_conf, word_count, conf_measured = state
    base_corrupt, r_corrupt = is_text_corrupted(ocr_text), is_text_corrupted(r_text)
    if base_corrupt != r_corrupt:
        return base_corrupt
    if r_measured and conf_measured:
        return r_conf > mean_conf or (r_words > word_count and not r_corrupt)
    return r_conf > mean_conf if r_measured else r_words > word_count


def _is_weak_ocr_state(
    state: tuple[str, float, int, bool], measured_gate: bool
) -> bool:
    ocr_text, mean_conf, word_count, _ = state
    return (
        not ocr_text
        or word_count < 5
        or (measured_gate and mean_conf < 60.0)
        or is_text_corrupted(ocr_text)
    )


def extract_ocr_pages(
    pdf_path: Path,
    page_numbers: list[int],
    images_output: Path | None = None,
    output_file: Path | None = None,
    ocr_dpi: int = OCR_DPI,
    ocr_engine: Literal["tesseract", "rapid"] = "tesseract",
    ocr_timeout: int = DEFAULT_OCR_TIMEOUT,
) -> list[tuple[int, str]]:
    """OCR each PDF page and return recognized text with quality assessments.

    A page MuPDF cannot load or render gets the ``ocr_page_render_failed``
    marker instead of raising, so the remaining pages are still recognized.

    A call that raises leaves behind no OCR page image or images directory it
    created.

    Raises:
        RuntimeError: If PyMuPDF, pytesseract, or the Tesseract binary is
            unavailable, or the PDF is password-protected.
        ValueError: If ``ocr_engine`` is invalid, or ``ocr_dpi`` or
            ``ocr_timeout`` is not a positive ``int``.
    """
    results = read_ocr_pages(
        pdf_path,
        page_numbers,
        images_output,
        output_file,
        ocr_dpi,
        ocr_engine,
        ocr_timeout,
    )
    return [(number, text) for number, text in results]


def read_ocr_pages(
    pdf_path: Path,
    page_numbers: list[int],
    images_output: Path | None = None,
    output_file: Path | None = None,
    ocr_dpi: int = OCR_DPI,
    ocr_engine: Literal["tesseract", "rapid"] = "tesseract",
    ocr_timeout: int = DEFAULT_OCR_TIMEOUT,
) -> list[tuple[int, str]]:
    """Return tuple-compatible worker results with recovery evidence attached.

    The returned list contains PageResult objects. The tuple annotation matches
    the page worker interface.

    Raises:
        RuntimeError: If the PDF is locked or the OCR backend cannot run.
        ValueError: If the engine, DPI, or ``ocr_timeout`` is invalid.
    """
    with discard_new_artefacts_on_error(
        images_output=images_output, output_file=output_file
    ):
        return cast(
            "list[tuple[int, str]]",
            _extract_ocr_pages(
                pdf_path,
                page_numbers,
                images_output,
                output_file,
                ocr_dpi,
                ocr_engine,
                ocr_timeout,
            ),
        )


def _extract_ocr_pages(
    pdf_path: Path,
    page_numbers: list[int],
    images_output: Path | None,
    output_file: Path | None,
    ocr_dpi: int,
    ocr_engine: Literal["tesseract", "rapid"],
    ocr_timeout: int = DEFAULT_OCR_TIMEOUT,
) -> list[PageResult]:
    """OCR the pages for :func:`extract_ocr_pages`, leaving cleanup to it."""
    if ocr_engine not in ("tesseract", "rapid"):
        raise ValueError('ocr_engine must be "tesseract" or "rapid"')
    require_positive_int(ocr_timeout, "ocr_timeout")
    if ocr_engine == "rapid":
        return _extract_rapid_pages(
            pdf_path, page_numbers, images_output, output_file, ocr_dpi
        )
    require_positive_int_dpi(ocr_dpi, "ocr_dpi")
    require_unlocked_pdf(pdf_path, get_pdf_metadata(pdf_path, assess=False))

    try:
        import pymupdf as fitz
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "OCR fallback requires PyMuPDF (`pymupdf`, a core dependency of "
            "pypdftomd). Reinstall pypdftomd or install "
            "`pymupdf` in your active environment."
        ) from exc
    try:
        import pytesseract  # pyright: ignore[reportMissingImports] — optional extra
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "OCR fallback requires the Tesseract backend (the pytesseract Python "
            "wrapper plus the tesseract executable). Install the [ocr-tesseract] "
            'extra (e.g. `pip install "pypdftomd[ocr-tesseract]"`). '
            "If the tesseract binary itself is missing or not on PATH, install it "
            "per the preflight guidance or set TESSERACT_CMD to its full path."
        ) from exc

    binary_not_found_exceptions, ocr_failure_exceptions = tesseract_exception_types(
        pytesseract
    )

    def _recognize(img: Any, config: str | None = None) -> tuple[str, float, int, bool]:
        cfg = config or DEFAULT_TESSERACT_CONFIG.format(dpi=ocr_dpi)
        ocr_raw, data = tesseract_recognition(img, config=cfg, timeout=ocr_timeout)
        text_out = (ocr_raw or "").strip()
        confs: list[float] = []
        conf_measured = isinstance(data, dict)
        if conf_measured:
            for c, t in zip(data.get("conf", []), data.get("text", [])):
                if str(t or "").strip():
                    try:
                        if (c_val := float(c)) >= 0:
                            confs.append(c_val)
                    except (ValueError, TypeError):
                        continue
            word_cnt = len(confs)
            return (
                text_out,
                (sum(confs) / word_cnt if word_cnt else 0.0),
                word_cnt,
                True,
            )
        return text_out, 0.0, (len(text_out.split()) if text_out else 0), False

    pages: list[PageResult] = []
    matrix = fitz.Matrix(ocr_dpi / 72, ocr_dpi / 72)
    fallback_dir = images_output or (output_file.parent if output_file else None)

    render_failures = _page_render_failure_types(fitz)
    with fitz.open(str(pdf_path)) as doc:
        for page_number in page_numbers:
            try:
                page = doc[page_number - 1]
                pix, image = _render_page_for_ocr(page, matrix=matrix)
            except render_failures as exc:
                pages.append(_unrenderable_page_result(page_number, exc))
                continue
            try:
                state: tuple[str, float, int, bool] = ("", 0.0, 0, False)
                ocr_failed, adopted = False, None
                try:
                    with image:
                        state = _recognize(image)
                        if _is_weak_ocr_state(state, state[3]):
                            image, state, adopted = _execute_osd_rotation(
                                image,
                                state,
                                recognize_fn=_recognize,
                                better_fn=lambda *c: _better_ocr_state(state, *c),
                                failure_types=ocr_failure_exceptions,
                                ocr_timeout=ocr_timeout,
                            )
                            if _is_weak_ocr_state(state, True):
                                for retry_template in PSM_RETRY_CONFIGS:
                                    retry_config = retry_template.format(dpi=ocr_dpi)
                                    try:
                                        cand = _recognize(image, config=retry_config)
                                        if _better_ocr_state(state, *cand):
                                            state = cand
                                    except ocr_failure_exceptions as exc:
                                        logger.debug(
                                            "PSM retry (%s) failed on page %d: %s",
                                            retry_config,
                                            page_number,
                                            exc,
                                        )
                except binary_not_found_exceptions as exc:
                    raise RuntimeError(
                        "Tesseract OCR binary not found on PATH. Please install tesseract-ocr."
                    ) from exc
                except ocr_failure_exceptions as exc:
                    ocr_failed = True
                    emit_warning(
                        logger,
                        f"Warning: OCR timed out or failed on page {page_number}: {exc}",
                    )

                fb = source_qualified_name(
                    pdf_path, f"page_{page_number:03d}_ocr_fallback.png"
                )
                res = _assemble_ocr_page_result(
                    doc,
                    page,
                    page_number,
                    pix,
                    state,
                    ocr_failed,
                    OCR_PROVENANCE,
                    fb,
                    images_output,
                    fallback_dir,
                    output_file,
                    pdf_path,
                )
                pages.append(res)
            finally:
                if adopted is not None:
                    try:
                        adopted.close()
                    except Exception as exc:
                        logger.debug("Failed to close adopted rotated image: %s", exc)
                pix = None

    return pages


def extract_rapid_pages(
    pdf_path: Path,
    page_numbers: list[int],
    images_output: Path | None = None,
    output_file: Path | None = None,
    ocr_dpi: int = OCR_DPI,
) -> list[tuple[int, str]]:
    """OCR pages with detection-first PP-OCRv6 (RapidOCR + OpenCV grayscale).

    A page MuPDF cannot load or render gets the ``ocr_page_render_failed``
    marker instead of raising, so the remaining pages are still recognized.

    A call that raises leaves behind no OCR page image or images directory it
    created.

    Raises:
        RuntimeError: If the PDF is password-protected (checked first), if
            ``rapidocr``, ``onnxruntime``, ``cv2``, or PyMuPDF are missing, or
            if the RapidOCR engine fails to initialize.
        ValueError: If ``ocr_dpi`` is not a positive ``int``.
    """
    with discard_new_artefacts_on_error(
        images_output=images_output, output_file=output_file
    ):
        results = _extract_rapid_pages(
            pdf_path, page_numbers, images_output, output_file, ocr_dpi
        )
        return [(number, text) for number, text in results]


def _extract_rapid_pages(
    pdf_path: Path,
    page_numbers: list[int],
    images_output: Path | None,
    output_file: Path | None,
    ocr_dpi: int,
) -> list[PageResult]:
    """OCR the pages for :func:`extract_rapid_pages`, leaving cleanup to it."""
    require_positive_int_dpi(ocr_dpi, "ocr_dpi")
    require_unlocked_pdf(pdf_path, get_pdf_metadata(pdf_path, assess=False))
    try:
        import pymupdf as fitz
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Rapid OCR requires PyMuPDF (`pymupdf`, a core dependency of "
            "pypdftomd). Reinstall pypdftomd or install "
            "`pymupdf` in your active environment."
        ) from exc
    try:
        import cv2  # pyright: ignore[reportMissingImports] — optional extra
        import numpy as np
        from rapidocr import (  # pyright: ignore[reportMissingImports] — optional extra
            RapidOCR,
        )
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Rapid OCR requires the [ocr-rapid] extra (rapidocr, onnxruntime, "
            "and opencv-python-headless). Install the [ocr-rapid] extra (e.g. "
            '`pip install "pypdftomd[ocr-rapid]"`).'
        ) from exc

    try:
        engine = RapidOCR()
    except Exception as exc:
        raise RuntimeError(
            "Rapid OCR engine initialization failed "
            f"({exc}); check the model download/cache and onnxruntime setup."
        ) from exc
    pages: list[PageResult] = []
    matrix = fitz.Matrix(ocr_dpi / 72, ocr_dpi / 72)
    fallback_dir = images_output or (output_file.parent if output_file else None)
    pdf_path = Path(pdf_path)

    render_failures = _page_render_failure_types(fitz)
    with fitz.open(str(pdf_path)) as doc:
        for page_number in page_numbers:
            try:
                page = doc[page_number - 1]
                pix, _image = _render_page_for_ocr(page, matrix=matrix)
            except render_failures as exc:
                pages.append(_unrenderable_page_result(page_number, exc))
                continue
            try:
                samples = np.frombuffer(pix.samples, dtype=np.uint8)
                channels = getattr(pix, "n", 3)
                if channels == 1:
                    gray = samples.reshape((pix.height, pix.width))
                else:
                    bgr = samples.reshape((pix.height, pix.width, channels))[:, :, :3]
                    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                ocr_failed = False
                try:
                    out = engine(gray)
                except Exception as exc:
                    ocr_failed = True
                    emit_warning(
                        logger,
                        f"Warning: Rapid OCR failed on page {page_number}: {exc}",
                    )
                    out = None
                txts = list(getattr(out, "txts", None) or []) if out is not None else []
                scores = (
                    list(getattr(out, "scores", None) or []) if out is not None else []
                )
                ocr_text = "\n".join(t for t in txts if t and t.strip())
                mean_conf = (
                    sum(float(s) for s in scores) / len(scores) * 100.0
                    if scores
                    else 0.0
                )
                fb = source_qualified_name(
                    pdf_path, f"page_{page_number:03d}_ocr_fallback.png"
                )
                state = (ocr_text, mean_conf, len(ocr_text.split()), True)
                res = _assemble_ocr_page_result(
                    doc,
                    page,
                    page_number,
                    pix,
                    state,
                    ocr_failed,
                    f"{OCR_PROVENANCE}[rapid]",
                    fb,
                    images_output,
                    fallback_dir,
                    output_file,
                    pdf_path,
                )
                pages.append(res)
            finally:
                pix = None
    return pages


def extract_ocr_text(
    pdf_path: Path,
    *,
    page_breaks: bool = True,
    page_numbers: list[int] | None = None,
    images_output: Path | None = None,
    output_file: Path | None = None,
    workers: int | None = None,
    ocr_dpi: int = OCR_DPI,
    ocr_engine: Literal["tesseract", "rapid"] = "tesseract",
    ocr_timeout: int = DEFAULT_OCR_TIMEOUT,
) -> str:
    """OCR selected PDF pages with optional concurrency and return formatted Markdown.

    A call that raises leaves behind no OCR page image or images directory it
    created.

    Raises:
        RuntimeError: If OCR engine dependencies are missing or the PDF is
            password-protected.
        ValueError: If ``ocr_dpi`` or ``ocr_timeout`` is not a positive ``int``.
    """
    with discard_new_artefacts_on_error(
        images_output=images_output, output_file=output_file
    ):
        return _extract_ocr_text(
            pdf_path,
            page_breaks=page_breaks,
            page_numbers=page_numbers,
            images_output=images_output,
            output_file=output_file,
            workers=workers,
            ocr_dpi=ocr_dpi,
            ocr_engine=ocr_engine,
            ocr_timeout=ocr_timeout,
        )


def _extract_ocr_text(
    pdf_path: Path,
    *,
    page_breaks: bool,
    page_numbers: list[int] | None,
    images_output: Path | None,
    output_file: Path | None,
    workers: int | None,
    ocr_dpi: int,
    ocr_engine: Literal["tesseract", "rapid"],
    ocr_timeout: int = DEFAULT_OCR_TIMEOUT,
) -> str:
    """OCR the pages for :func:`extract_ocr_text`, leaving cleanup to it."""
    require_positive_int_dpi(ocr_dpi, "ocr_dpi")
    require_positive_int(ocr_timeout, "ocr_timeout")
    meta = get_pdf_metadata(pdf_path, assess=False)
    require_unlocked_pdf(pdf_path, meta)
    if page_numbers is None:
        page_numbers = list(range(1, meta["page_count"] + 1))
    pages = parallel_process_pages(
        extract_ocr_pages,
        pdf_path,
        page_numbers,
        workers=workers,
        worker_failure_kind="ocr_page_render_failed",
        images_output=images_output,
        output_file=output_file,
        ocr_dpi=ocr_dpi,
        ocr_engine=ocr_engine,
        ocr_timeout=ocr_timeout,
    )
    return format_pages(pages, page_breaks=page_breaks)


def emit_backend_stderr(message: str | None) -> None:
    if message:
        emit_warning(logger, message)


def append_backend_warning(text: str, page_number: int, ocr_engine: str) -> str:
    marker = OCR_BACKEND_UNAVAILABLE_WARNING.format(
        engine=ocr_engine, page_number=page_number
    )
    return f"{text}\n\n{marker}" if text.strip() else marker


__all__ = [
    "DEFAULT_OCR_TIMEOUT",
    "OCR_DPI",
    "DEFAULT_TESSERACT_CONFIG",
    "PSM_RETRY_CONFIGS",
    "TYPE3_FONT_WARNING",
    "OCR_TIMEOUT_WARNING",
    "UNMAPPED_GLYPH_WARNING",
    "OCR_PROVENANCE",
    "OCR_BACKEND_UNAVAILABLE_WARNING",
    "EMPTY_OCR_MARKER",
    "tesseract_recognition",
    "_execute_osd_rotation",
    "_assemble_ocr_page_result",
    "emit_backend_stderr",
    "append_backend_warning",
    "extract_ocr_pages",
    "extract_rapid_pages",
    "probe_ocr_backend",
    "extract_ocr_text",
]
