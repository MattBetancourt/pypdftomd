"""OCR recognition workflows: Tesseract and RapidOCR backends, page rasterization, and visual fallback generation."""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from pypdftomd.artifacts import discard_new_artifacts_on_error
from pypdftomd.concurrency import parallel_process_pages
from pypdftomd.content_streams import ContentStreamCheck
from pypdftomd.markers import (
    EMPTY_OCR_MARKER,
    LOW_CONFIDENCE_MARKER_WITH_IMAGE_TEMPLATE,
    LOW_CONFIDENCE_MARKER_WITHOUT_IMAGE_TEMPLATE,
    OCR_BACKEND_UNAVAILABLE_WARNING,
    OCR_PAGE_RENDER_FAILED_WARNING,
    OCR_TIMEOUT_WARNING,
    TYPE3_FONT_WARNING,
    UNMAPPED_GLYPH_WARNING,
    has_marker_line,
    neutralize_marker_lookalikes,
    sanitize_marker_text,
)
from pypdftomd.metadata import (
    format_pages,
    get_pdf_metadata,
    require_unlocked_pdf,
)
from pypdftomd.quality import is_text_corrupted
from pypdftomd.rendering import RasterLimitError, render_page_pixmap
from pypdftomd.stderr_warnings import emit_warning
from pypdftomd.table_format import source_qualified_name
from pypdftomd.tesseract import (
    TesseractBinaryNotFound,
    probe_ocr_backend,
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

    import pymupdf
    from PIL import Image

logger = logging.getLogger(__name__)


_RENDER_FAILED_PREFIX = OCR_PAGE_RENDER_FAILED_WARNING[
    : OCR_PAGE_RENDER_FAILED_WARNING.index("{")
]
OCR_PROVENANCE = "<!-- extraction: local-ocr -->"
OCR_DPI = 300
DEFAULT_OCR_TIMEOUT = 60
DEFAULT_TESSERACT_CONFIG = "--dpi {dpi} --psm 4 -c preserve_interword_spaces=1"
PSM_RETRY_CONFIGS = (
    "--dpi {dpi} --psm 6 -c preserve_interword_spaces=1",
    "--dpi {dpi} --psm 11 -c preserve_interword_spaces=1",
)


def _render_page_for_ocr(
    page: pymupdf.Page, ocr_dpi: int
) -> tuple[pymupdf.Pixmap, Image.Image]:
    """Render a PDF page to a Pixmap and convert it to a grayscale PIL Image."""
    from PIL import Image

    pix = render_page_pixmap(page, dpi=ocr_dpi, grayscale=True)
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
    """Return errors meaning the document cannot supply a page for OCR.

    Damaged or unsupported page data, decoder failures, resource limits, and OS
    read failures degrade only that page. MuPDF argument errors (caller bugs)
    and Python exceptions are not included and still propagate.
    """
    mupdf = fitz.mupdf
    return (
        RasterLimitError,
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

    The OSD call runs the same resolved command as recognition, per call.
    Tesseract recognition failures (``failure_types``), a command that cannot
    be found or started, and unparsable OSD output are skipped; other Python
    and argument errors propagate.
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
                template.format(
                    conf_val=conf_val,
                    fallback_filename=sanitize_marker_text(fallback_filename),
                )
            )
        page_parts.append(neutralize_marker_lookalikes(ocr_text))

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
    if not ocr_text:
        return True
    base_corrupt, r_corrupt = is_text_corrupted(ocr_text), is_text_corrupted(r_text)
    if base_corrupt != r_corrupt:
        return base_corrupt
    if r_measured and conf_measured:
        # Compare zero-score coverage only when both passes have scored words.
        if r_conf == mean_conf == 0.0:
            return 0 < word_count < r_words and not r_corrupt
        # Weight confidence quadratically so a lone high-confidence word or
        # noisy extra low-confidence words cannot displace readable coverage.
        return r_words * (r_conf**2) > word_count * (mean_conf**2)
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
        RuntimeError: If PyMuPDF or the Tesseract binary is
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
    *,
    check_unlocked: bool = True,
    check_damage: bool = False,
) -> list[tuple[int, str]]:
    """Return tuple-compatible worker results with recovery evidence attached.

    The returned list contains PageResult objects. The tuple annotation matches
    the page worker interface.

    Args:
        check_unlocked: Verify that ``pdf_path`` is unlocked before OCR. Set to
            ``False`` only when the caller has already verified the document.
        check_damage: Add ``damaged_page`` to the warnings of each page whose
            content is missing or damaged in the file. The text is unchanged.

    Raises:
        RuntimeError: If the PDF is locked (when ``check_unlocked`` is ``True``)
            or the OCR backend cannot run.
        ValueError: If the engine, DPI, or ``ocr_timeout`` is invalid.
    """
    with discard_new_artifacts_on_error(
        images_output=images_output, output_file=output_file
    ):
        pages = _extract_ocr_pages(
            pdf_path,
            page_numbers,
            images_output,
            output_file,
            ocr_dpi,
            ocr_engine,
            ocr_timeout,
            check_unlocked=check_unlocked,
        )
        if check_damage:
            pages = _flag_damaged_pages(pdf_path, pages)
        return cast("list[tuple[int, str]]", pages)


def _flag_damaged_pages(pdf_path: Path, pages: list[PageResult]) -> list[PageResult]:
    """Add ``damaged_page`` to the warnings of each page with damaged content."""
    import pymupdf

    with pymupdf.open(str(pdf_path)) as doc:
        damage = ContentStreamCheck(doc, pdf_path)
        damaged = {
            page.page_number
            for page in pages
            # A page that failed to render is read again by the caller.
            if not has_marker_line(page.text, _RENDER_FAILED_PREFIX)
            and damage.is_damaged(doc[page.page_number - 1], parse=True)
        }
    return [
        replace(page, warnings=page.warnings | {"damaged_page"})
        if page.page_number in damaged
        else page
        for page in pages
    ]


def _extract_ocr_pages(
    pdf_path: Path,
    page_numbers: list[int],
    images_output: Path | None,
    output_file: Path | None,
    ocr_dpi: int,
    ocr_engine: Literal["tesseract", "rapid"],
    ocr_timeout: int = DEFAULT_OCR_TIMEOUT,
    *,
    check_unlocked: bool = True,
) -> list[PageResult]:
    """OCR the pages for :func:`extract_ocr_pages`, leaving cleanup to it."""
    if ocr_engine not in ("tesseract", "rapid"):
        raise ValueError('ocr_engine must be "tesseract" or "rapid"')
    require_positive_int(ocr_timeout, "ocr_timeout")
    if ocr_engine == "rapid":
        return _extract_rapid_pages(
            pdf_path,
            page_numbers,
            images_output,
            output_file,
            ocr_dpi,
            check_unlocked=check_unlocked,
        )
    require_positive_int_dpi(ocr_dpi, "ocr_dpi")
    if check_unlocked:
        require_unlocked_pdf(pdf_path, get_pdf_metadata(pdf_path, assess=False))

    try:
        import pymupdf as fitz
    except ImportError as exc:
        raise RuntimeError(
            "OCR fallback requires PyMuPDF (`pymupdf`, a core dependency of "
            "pypdftomd). Reinstall pypdftomd or install "
            "`pymupdf` in your active environment."
        ) from exc

    binary_not_found_exceptions: tuple[type[BaseException], ...] = (
        TesseractBinaryNotFound,
    )
    ocr_failure_exceptions: tuple[type[BaseException], ...] = (
        TimeoutError,
        RuntimeError,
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
    fallback_dir = images_output or (output_file.parent if output_file else None)

    render_failures = _page_render_failure_types(fitz)
    with fitz.open(str(pdf_path)) as doc:
        for page_number in page_numbers:
            try:
                page = doc[page_number - 1]
                pix, image = _render_page_for_ocr(page, ocr_dpi)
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
                            if _is_weak_ocr_state(state, state[3]):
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
                    pix if adopted is None else adopted,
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
    """OCR pages with detection-first PP-OCRv6 (RapidOCR).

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
    with discard_new_artifacts_on_error(
        images_output=images_output, output_file=output_file
    ):
        results = _extract_rapid_pages(
            pdf_path, page_numbers, images_output, output_file, ocr_dpi
        )
        return [(number, text) for number, text in results]


def _rapid_result_values(result: Any, field: str) -> list[Any]:
    """Read one RapidOCR result field as a list without truth-value checks.

    RapidOCR exposes ``txts`` and ``scores`` as tuples or
    ``None``; a truth test would raise on ndarray containers, so the field is
    compared to ``None`` by identity and read by iteration.
    """
    values = getattr(result, field, None)
    return list(values) if values is not None else []


_RAPID_OCR_CACHE: tuple[int, Any, Any] | None = None
_RAPID_OCR_CACHE_LOCK = threading.Lock()


def _get_rapid_ocr_engine(rapid_ocr_cls: Any) -> Any:
    """Return a cached RapidOCR instance for ``rapid_ocr_cls`` in this process.

    Keyed by ``(os.getpid(), rapid_ocr_cls)`` so forked child workers never
    inherit a parent-initialized ONNXRuntime session and monkeypatched or
    reloaded classes never receive a stale instance. Failed initializations
    are not cached.
    """
    global _RAPID_OCR_CACHE
    pid = os.getpid()
    with _RAPID_OCR_CACHE_LOCK:
        cache = _RAPID_OCR_CACHE
        if cache is not None and cache[0] == pid and cache[1] is rapid_ocr_cls:
            return cache[2]
        engine = rapid_ocr_cls()
        _RAPID_OCR_CACHE = (pid, rapid_ocr_cls, engine)
        return engine


def _extract_rapid_pages(
    pdf_path: Path,
    page_numbers: list[int],
    images_output: Path | None,
    output_file: Path | None,
    ocr_dpi: int,
    *,
    check_unlocked: bool = True,
) -> list[PageResult]:
    """OCR the pages for :func:`extract_rapid_pages`, leaving cleanup to it."""
    require_positive_int_dpi(ocr_dpi, "ocr_dpi")
    if check_unlocked:
        require_unlocked_pdf(pdf_path, get_pdf_metadata(pdf_path, assess=False))
    try:
        import pymupdf as fitz
    except ImportError as exc:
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
        engine = _get_rapid_ocr_engine(RapidOCR)
    except Exception as exc:
        raise RuntimeError(
            "Rapid OCR engine initialization failed "
            f"({exc}); check the model download/cache and onnxruntime setup."
        ) from exc
    pages: list[PageResult] = []
    fallback_dir = images_output or (output_file.parent if output_file else None)
    pdf_path = Path(pdf_path)

    render_failures = _page_render_failure_types(fitz)
    with fitz.open(str(pdf_path)) as doc:
        for page_number in page_numbers:
            try:
                page = doc[page_number - 1]
                pix = render_page_pixmap(page, dpi=ocr_dpi, grayscale=True)
            except render_failures as exc:
                pages.append(_unrenderable_page_result(page_number, exc))
                continue
            try:
                samples = np.frombuffer(pix.samples, dtype=np.uint8)
                channels = getattr(pix, "n", 3)
                if channels == 1:
                    image = samples.reshape((pix.height, pix.width))
                else:
                    # PyMuPDF orders pixmap samples RGB, while RapidOCR reads
                    # 3-channel ndarray input as BGR, so deliver BGR samples.
                    rgb = samples.reshape((pix.height, pix.width, channels))[:, :, :3]
                    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                ocr_failed = False
                try:
                    out = engine(image)
                except Exception as exc:
                    ocr_failed = True
                    emit_warning(
                        logger,
                        f"Warning: Rapid OCR failed on page {page_number}: {exc}",
                    )
                    out = None
                txts = _rapid_result_values(out, "txts")
                scores = _rapid_result_values(out, "scores")
                ocr_text = "\n".join(t for t in txts if t and t.strip())
                mean_conf = (
                    sum(float(s) for s in scores) / len(scores) * 100.0
                    if scores
                    else 0.0
                )
                fb = source_qualified_name(
                    pdf_path, f"page_{page_number:03d}_ocr_fallback.png"
                )
                state = (ocr_text, mean_conf, len(ocr_text.split()), bool(scores))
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
    with discard_new_artifacts_on_error(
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
        read_ocr_pages,
        pdf_path,
        page_numbers,
        workers=workers,
        worker_failure_kind="ocr_page_render_failed",
        images_output=images_output,
        output_file=output_file,
        ocr_dpi=ocr_dpi,
        ocr_engine=ocr_engine,
        ocr_timeout=ocr_timeout,
        check_unlocked=False,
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
    "emit_backend_stderr",
    "append_backend_warning",
    "extract_ocr_pages",
    "extract_rapid_pages",
    "probe_ocr_backend",
    "extract_ocr_text",
]
