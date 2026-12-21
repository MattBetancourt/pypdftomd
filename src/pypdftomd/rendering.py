"""PyMuPDF visual rendering functions, Pixmap conversion, image extraction, and contact sheets."""

from __future__ import annotations

import logging
import math
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from pypdftomd.artifacts import (
    discard_new_artifacts_on_error,
    make_output_directory,
    publish_output,
)
from pypdftomd.concurrency import (
    parallel_process_pages,
    resolve_worker_count,
)
from pypdftomd.stderr_warnings import emit_warning
from pypdftomd.table_format import source_id, source_qualified_name
from pypdftomd.types import (
    PageResult,
    require_positive_int,
    require_positive_int_dpi,
)
from pypdftomd.vector_art import (
    detect_dense_vector_figures,
    is_dense_image_page,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    import pymupdf

logger = logging.getLogger(__name__)

# OCR can keep the pixmap, a sample copy, and a decoded image at once.
_MAX_RASTER_BYTES = 128 * 1024 * 1024
# MuPDF's fz_round_rect clamps to the exact-integer range of its float bounds.
_MAX_RASTER_COORDINATE = 1 << 24

# Embedded image extensions are decided at write time, so name bounds reserve room.
_IMAGE_EXTENSION_RESERVE = "." + "x" * 7


# ``img_p<page>_b<block>.<ext>`` preceded by nothing (legacy) or the whole
# ``<stem>_<12 hex>_`` source prefix, so a stem like ``foo_img_p1_b2`` cannot match.
_EMBEDDED_IMAGE_NAME = re.compile(r"^(?:.*_[0-9a-f]{12}_)?img_p(\d+)_b(\d+)\.")
_VECTOR_FIGURE_NAME = re.compile(r"^(?:.*_[0-9a-f]{12}_)?vec_p(\d+)_r(\d+)\.")
_FALLBACK_IMAGE_NAME = re.compile(r"^(?:.*_)?page_(\d+)_(?:ocr|rapid)_fallback\.")


class RasterLimitError(RuntimeError):
    """The requested page raster exceeds the supported size or pixel coordinates."""


def render_page_pixmap(
    page: pymupdf.Page,
    *,
    dpi: int = 72,
    clip: pymupdf.Rect | None = None,
    grayscale: bool = False,
    set_dpi: bool = False,
) -> pymupdf.Pixmap:
    """Render a page or displayed clip after checking its uncompressed raster size.

    Set ``set_dpi`` to record the requested density in the pixmap metadata.

    Raises:
        RasterLimitError: If the raster exceeds 128 MiB or MuPDF's pixel range.
    """
    import pymupdf

    try:
        scale = dpi / 72
    except OverflowError as exc:
        raise RasterLimitError(
            "Page raster exceeds MuPDF's pixel range. Use a lower DPI."
        ) from exc
    matrix = pymupdf.Matrix(scale, scale)
    bounds = page.rect
    if clip is not None:
        bounds &= clip
    projected = bounds * matrix
    if any(
        not math.isfinite(edge) or abs(edge) > _MAX_RASTER_COORDINATE
        for edge in projected
    ):
        raise RasterLimitError(
            "Page raster exceeds MuPDF's pixel range. Use a lower DPI."
        )

    pixels = projected.irect
    colorspace = pymupdf.csGRAY if grayscale else pymupdf.csRGB
    # The draw pixmap uses packed, 8-bit color samples with no alpha or spot colors.
    if pixels.width * pixels.height * colorspace.n > _MAX_RASTER_BYTES:
        number = page.number
        label = f"Page {number + 1}" if number is not None else "Page"
        raise RasterLimitError(
            f"{label} raster at {dpi} DPI is {pixels.width} x "
            f"{pixels.height} pixels and exceeds the 128 MiB raster limit. Use a lower DPI."
        )

    pixmap = page.get_pixmap(
        matrix=matrix, clip=clip, colorspace=colorspace, alpha=False
    )
    if set_dpi:
        pixmap.set_dpi(dpi, dpi)
    return pixmap


def _image_stem(pdf_path: Path | None, page_number: int, block_no: int | str) -> str:
    """Return the source-qualified stem of an embedded image, without extension."""
    qualified = source_qualified_name(
        pdf_path, f"img_p{page_number}_b{block_no}{_IMAGE_EXTENSION_RESERVE}"
    )
    return qualified.removesuffix(_IMAGE_EXTENSION_RESERVE)


def format_image_path(img_path: Path, output_file: Path | None = None) -> str:
    """Format an image path relative to the output file's directory or cwd.

    Args:
        img_path: Path to the image file to format.
        output_file: Optional path of destination output file used as relative base directory.

    Returns:
        str: Relative or normalized image path, percent-encoded per segment so
            spaces, parentheses and ``#`` in file names stay valid as a
            Markdown link destination. The file on disk keeps its name.
    """
    base = output_file.parent if output_file else Path.cwd()
    try:
        path = os.path.relpath(img_path.absolute(), base.absolute())
    except ValueError:
        path = str(img_path)
    return quote(path.replace("\\", "/"), safe="/:")


def write_ocr_page_visual_fallback(
    pix: Any,
    page_number: int,
    images_output: Path | None,
    output_file: Path | None = None,
    fallback_stem: str | None = None,
) -> str | None:
    """Save an OCR-rendered page image and return a Markdown reference link.

    ``pix`` is the image the recognizer read, a PyMuPDF pixmap or a PIL image
    (both expose ``save``), so the file shows any orientation correction OCR adopted.
    """
    if images_output is None:
        return None
    make_output_directory(images_output)
    stem = fallback_stem or f"page_{page_number:03}_ocr_fallback"
    image_path = images_output / f"{stem}.png"
    try:
        with publish_output(image_path) as temporary:
            pix.save(str(temporary))
    except Exception as exc:
        emit_warning(
            logger,
            f"Warning: failed to save OCR visual fallback for page {page_number}: {exc}",
        )
        return None
    rel_path = format_image_path(image_path, output_file)
    return (
        f"![Visual fallback for page {page_number}; inspect equations, tables, "
        f"and unreadable glyphs]({rel_path})"
    )


def _displayed_rect(
    page: Any, bbox: tuple[float, float, float, float] | list[float]
) -> Any:
    """Map a native-frame bbox to the displayed page rectangle, clamped to the page.

    ``bbox`` shares the native, unrotated text/image frame. Translate to the
    derotated page origin, rotate once, and clamp to the displayed page. The
    origin adjustment accounts for UserUnit scaling when PyMuPDF's rotation
    matrix uses unscaled CropBox dimensions. The result is empty when the bbox
    lies outside the displayed page.
    """
    import pymupdf

    native_rect = page.rect * page.derotation_matrix
    raw_rect = pymupdf.Rect(
        bbox[0] + native_rect.x0,
        bbox[1] + native_rect.y0,
        bbox[2] + native_rect.x0,
        bbox[3] + native_rect.y0,
    )
    return raw_rect * page.rotation_matrix & page.rect


def persist_page_image(
    doc: Any,
    page: Any,
    page_number: int,
    block_no: int,
    bbox: tuple[float, float, float, float] | list[float],
    images_output: Path,
    image_info: Callable[[], list[dict[str, Any]]],
    raw_image_bytes: bytes | None = None,
    raw_image_ext: str = "png",
    output_file: Path | None = None,
    pdf_path: Path | None = None,
) -> str | None:
    """Save a page image block if it meets the size threshold and return its Markdown reference.

    Args:
        doc: PyMuPDF Document object containing the page and embedded image xrefs.
        page: PyMuPDF Page object where the image is positioned.
        page_number: 1-indexed page number containing the image.
        block_no: Block index of the image within the page.
        bbox: Bounding box tuple or list (x0, y0, x1, y1) defining image geometry.
        images_output: Directory path where the image file should be persisted.
        image_info: Zero-argument callable returning the page's image metadata
            dictionaries (``page.get_image_info(xrefs=True)``). It is called only
            when the raw bytes are missing or unwritable and the xref must be
            looked up, so a page whose images all carry raw bytes never reads it.
            The caller memoizes it when several images share the page.
        raw_image_bytes: Optional raw bytes of the image if already extracted.
        raw_image_ext: File extension for raw image bytes (default: 'png').
        output_file: Optional destination file path used to resolve relative Markdown links.
        pdf_path: Source document; file names are qualified by its identity so
            documents sharing ``images_output`` do not overwrite each other.

    Returns:
        str | None: Markdown image reference link string, or None if the image was
            smaller than the size threshold or saving failed.
    """
    x0, y0, x1, y1 = bbox[0], bbox[1], bbox[2], bbox[3]
    width, height = x1 - x0, y1 - y0
    if width < 30 or height < 30:
        return None

    make_output_directory(images_output)
    img_saved = False
    stem = _image_stem(pdf_path, page_number, block_no)
    img_path = images_output / f"{stem}.png"

    if raw_image_bytes:
        ext = raw_image_ext or "png"
        img_path = images_output / f"{stem}.{ext}"
        try:
            with publish_output(img_path) as temporary:
                temporary.write_bytes(raw_image_bytes)
            img_saved = True
        except Exception as exc:
            logger.debug(
                "Raw image write failed for page %d block %d: %s",
                page_number,
                block_no,
                exc,
            )
            img_saved = False

    if not img_saved:
        xref = 0
        for info in image_info():
            ib = info.get("bbox", (0, 0, 0, 0))
            if abs(ib[0] - x0) < 2.0 and abs(ib[1] - y0) < 2.0:
                xref = info.get("xref", 0)
                break
        if xref:
            try:
                base_img = doc.extract_image(xref)
                if base_img and "image" in base_img:
                    ext = base_img.get("ext", "png")
                    img_path = images_output / f"{stem}.{ext}"
                    with publish_output(img_path) as temporary:
                        temporary.write_bytes(base_img["image"])
                    img_saved = True
            except Exception as exc:
                logger.debug(
                    "Extracted image write failed for page %d block %d: %s",
                    page_number,
                    block_no,
                    exc,
                )
                img_saved = False

    if not img_saved:
        try:
            clip = _displayed_rect(page, (x0, y0, x1, y1))
            if clip.is_empty or clip.width <= 0 or clip.height <= 0:
                return None
            pix = render_page_pixmap(page, clip=clip)
            # The fallback renders a pixmap, which saves as PNG: never inherit
            # the extension of the encoded-image write that failed above.
            img_path = images_output / f"{stem}.png"
            with publish_output(img_path) as temporary:
                pix.save(str(temporary))
            img_saved = True
        except Exception as exc:
            emit_warning(
                logger,
                f"Warning: failed to persist image p{page_number}_b{block_no}: {exc}",
            )

    if img_saved:
        rel_path = format_image_path(img_path, output_file)
        return f"![Image p{page_number}_b{block_no}]({rel_path})"

    return None


def persist_vector_figure(
    page: Any,
    page_number: int,
    region_index: int,
    bbox: tuple[float, float, float, float] | list[float],
    images_output: Path,
    *,
    dpi: int = 150,
    output_file: Path | None = None,
    pdf_path: Path | None = None,
) -> str | None:
    """Render one dense vector-figure region to PNG and return its Markdown link.

    ``bbox`` shares the native, unrotated text/image frame; it is mapped to the
    displayed page rectangle before rasterizing at ``dpi`` DPI.
    """
    rotated_rect = _displayed_rect(page, bbox)
    if rotated_rect.is_empty or rotated_rect.width <= 0 or rotated_rect.height <= 0:
        return None

    try:
        pix = render_page_pixmap(page, dpi=dpi, clip=rotated_rect, set_dpi=True)
    except RasterLimitError as exc:
        emit_warning(
            logger,
            f"Warning: vector figure extraction failed on page {page_number}: {exc}",
        )
        return None
    if pix.width <= 0 or pix.height <= 0:
        return None

    make_output_directory(images_output)
    filename = source_qualified_name(
        pdf_path, f"vec_p{page_number}_r{region_index}.png"
    )
    img_path = images_output / filename
    with publish_output(img_path) as temporary:
        pix.save(str(temporary))

    rel_path = format_image_path(img_path, output_file)
    return f"![Vector figure p{page_number}_r{region_index}]({rel_path})"


def extract_page_images(
    doc: Any,
    page: Any,
    page_number: int,
    images_output: Path,
    output_file: Path | None = None,
    pdf_path: Path | None = None,
) -> list[str]:
    """Extract non-trivial images from a page to images_output and return Markdown reference strings.

    Args:
        doc: PyMuPDF Document object containing the page and image xrefs.
        page: PyMuPDF Page object to extract images from.
        page_number: 1-indexed page number being processed.
        images_output: Directory path where extracted images should be saved.
        output_file: Optional path to destination Markdown file for resolving relative links.
        pdf_path: Source document whose identity qualifies the written file names.

    Returns:
        list[str]: List of Markdown image reference links for all successfully extracted images.
            ``page.get_image_info`` is read once, on the first image block that passes
            the size gate; a failure there aborts the page's image loop with a warning.
    """
    make_output_directory(images_output)
    image_refs: list[str] = []
    try:
        import pymupdf as fitz  # pymupdf is canonical; fitz is the deprecated alias

        if is_dense_image_page(page):
            native_rect = page.rect * page.derotation_matrix
            unrotated_rect = (
                0.0,
                0.0,
                float(native_rect.width),
                float(native_rect.height),
            )
            figures = detect_dense_vector_figures(
                page, unrotated_rect, include_images=True
            )
            for region_index, figure in enumerate(figures):
                ref = persist_vector_figure(
                    page,
                    page_number,
                    region_index,
                    figure.bbox,
                    images_output,
                    output_file=output_file,
                    pdf_path=pdf_path,
                )
                if ref:
                    image_refs.append(ref)
            return image_refs

        blocks = page.get_text("blocks", flags=fitz.TEXT_PRESERVE_IMAGES, sort=True)
        image_info_memo: list[list[dict[str, Any]]] = []

        def _image_info() -> list[dict[str, Any]]:
            if not image_info_memo:
                image_info_memo.append(page.get_image_info(xrefs=True))
            return image_info_memo[0]

        for b in blocks:
            if b[6] != 1:
                continue
            ref = persist_page_image(
                doc=doc,
                page=page,
                page_number=page_number,
                block_no=b[5],
                bbox=(b[0], b[1], b[2], b[3]),
                images_output=images_output,
                image_info=_image_info,
                output_file=output_file,
                pdf_path=pdf_path,
            )
            if ref:
                image_refs.append(ref)
    except Exception as exc:
        msg = f"Warning: image extraction failed on page {page_number}: {exc}"
        emit_warning(logger, msg)

    return image_refs


def list_page_images(pdf_path: Path, pages: str | None = None) -> list[dict[str, Any]]:
    """Inventory embedded image blocks without writing any files.

    Read-only preview for the "look before you jump" step: reports every
    raster image block on the selected pages with its block number,
    bounding box, and size so a caller can decide which pages merit a
    full ``--images-output`` extraction. ``kept`` mirrors the 30-unit
    size filter in :func:`persist_page_image` — ``kept: false`` blocks
    are decorative icons discarded at extraction, so do not go looking
    for them. ``predicted_stem`` matches the
    ``<pdf-stem>_<source-id>_img_p{PAGE}_b{BLOCK}`` filename stem extraction
    will use (extension is decided at write time from the image data, so only
    the stem is predictable).

    Args:
        pdf_path: Path to the input PDF file.
        pages: Optional comma-separated page range string (e.g., '1-3,5').
            If None, inventories all pages in the PDF.

    Returns:
        List of dicts with ``page_number`` (1-indexed), ``block_no``,
        ``bbox`` ([x0, y0, x1, y1] in points), ``width``, ``height``,
        ``kept`` (bool), and ``predicted_stem`` (str), in page order.

    Raises:
        RuntimeError: If PyMuPDF (fitz) is not installed or the PDF is
            password-protected.
        ValueError: If pages contains invalid numbers, malformed ranges, or
            out-of-bounds page numbers.
    """
    try:
        import pymupdf as fitz  # pymupdf is canonical; fitz is the deprecated alias
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Image inventory requires PyMuPDF (`pymupdf`, a core dependency of "
            "pypdftomd). Reinstall pypdftomd or install "
            "`pymupdf` in your active environment."
        ) from exc

    from pypdftomd.metadata import (
        get_pdf_metadata,
        require_unlocked_pdf,
        selected_page_numbers,
    )

    metadata = get_pdf_metadata(pdf_path, assess=False)
    require_unlocked_pdf(pdf_path, metadata)
    page_numbers = selected_page_numbers(metadata["page_count"], pages)
    inventory: list[dict[str, Any]] = []

    with fitz.open(str(pdf_path)) as doc:
        for page_number in page_numbers:
            page = doc[page_number - 1]
            if is_dense_image_page(page):
                continue
            blocks = page.get_text("blocks", flags=fitz.TEXT_PRESERVE_IMAGES, sort=True)
            for b in blocks:
                if b[6] != 1:
                    continue
                x0, y0, x1, y1 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
                width, height = x1 - x0, y1 - y0
                inventory.append(
                    {
                        "page_number": page_number,
                        "block_no": b[5],
                        "bbox": [x0, y0, x1, y1],
                        "width": round(width, 2),
                        "height": round(height, 2),
                        "kept": width >= 30 and height >= 30,
                        "predicted_stem": _image_stem(pdf_path, page_number, b[5]),
                    }
                )

    return inventory


def _validate_contact_sheet_destination(target: Path, pdf_path: Path | None) -> None:
    """Reject contact sheet destinations that are directories or alias ``pdf_path``.

    Raises:
        ValueError: If ``target`` is an existing directory or refers to ``pdf_path``.
    """
    if pdf_path is not None:
        same_source = target.resolve() == pdf_path.resolve()
        if not same_source:
            try:
                same_source = target.samefile(pdf_path)
            except FileNotFoundError:
                pass
        if same_source:
            msg = "Contact sheet path must not refer to the source PDF."
            raise ValueError(msg)
    if target.exists() and target.is_dir():
        msg = f"Contact sheet path is a directory: {target}"
        raise ValueError(msg)


def write_contact_sheets(
    images_output: Path,
    out_path: Path,
    cols: int = 6,
    thumb: int = 220,
    max_per_sheet: int = 48,
    pdf_path: Path | None = None,
    image_paths: Sequence[Path] | None = None,
) -> list[Path]:
    """Render labeled grid montage contact sheets of extracted images.

    Only files named ``[<pdf-stem>_<source-id>_]img_p<page>_b<block>.<ext>``
    (embedded raster images), ``[<pdf-stem>_<source-id>_]vec_p<page>_r<idx>.<ext>``
    (rendered dense vector figures), or ``*page_<page>_ocr_fallback.<ext>`` /
    ``*page_<page>_rapid_fallback.<ext>`` (OCR-path page renders) are
    packed, sorted by page then block. With ``pdf_path`` only that
    document's source-qualified files are packed, so a directory shared by
    several documents yields one sheet per document. ``*_unmapped_fallback.png`` renders
    from the embedded path are EXCLUDED — open those directly, they never
    appear on the sheet. A suffixless ``out_path`` publishes as ``.png``,
    on the single sheet as on the numbered overflow sheets.

    Args:
        images_output: Directory containing source image files to assemble into sheets.
        out_path: Base output path for contact sheet image files.
        cols: Number of image thumbnail columns per grid row (default: 6).
        thumb: Maximum pixel width and height for square thumbnail slots (default: 220).
        max_per_sheet: Maximum number of image thumbnails to pack into a single sheet before
            creating a new one (default: 48).
        pdf_path: Optional source document; when given, only files carrying its
            source id are packed.
        image_paths: Optional explicit sequence of candidate image files to pack.
            When provided, only those paths are considered (still subject to file,
            extension, ``pdf_path`` source-id, and filename-pattern filtering) instead
            of scanning ``images_output``.

    Returns:
        list[Path]: List of paths to the generated contact sheet image files.

    Raises:
        RuntimeError: If Pillow is not installed.
        ValueError: If ``cols`` or ``max_per_sheet`` is not a positive ``int``, or
            if ``out_path`` or any resolved sheet path is an existing directory or
            refers to ``pdf_path``.
    """
    require_positive_int(cols, "cols")
    require_positive_int(max_per_sheet, "max_per_sheet")
    _validate_contact_sheet_destination(out_path, pdf_path)
    if not out_path.suffix:
        _validate_contact_sheet_destination(out_path.with_suffix(".png"), pdf_path)

    candidates: Iterable[Path]
    if image_paths is None:
        if not images_output.exists() or not images_output.is_dir():
            return []
        candidates = images_output.iterdir()
    else:
        candidates = image_paths

    # Match the id, not the whole prefix: the readable stem may be truncated.
    source_marker = (
        re.compile(
            rf"_{source_id(pdf_path)}_"
            r"(?:img_p\d+_b\d+|vec_p\d+_r\d+|page_\d+_(?:ocr|rapid)_fallback)\."
        )
        if pdf_path
        else None
    )

    def _img_sort_key(p: Path) -> tuple[int, int, int, int, str]:
        m = _EMBEDDED_IMAGE_NAME.match(p.name)
        if m:
            return (0, int(m.group(1)), 0, int(m.group(2)), p.name)
        m_vec = _VECTOR_FIGURE_NAME.match(p.name)
        if m_vec:
            return (0, int(m_vec.group(1)), 1, int(m_vec.group(2)), p.name)
        m_fallback = _FALLBACK_IMAGE_NAME.match(p.name)
        if m_fallback:
            return (1, int(m_fallback.group(1)), 0, 0, p.name)
        return (2, 999999, 0, 999999, p.name)

    image_extensions = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}
    selected_images = [
        p
        for p in candidates
        if p.is_file()
        and p.suffix.lower() in image_extensions
        and (source_marker is None or source_marker.search(p.name))
        and (
            _EMBEDDED_IMAGE_NAME.match(p.name)
            or _VECTOR_FIGURE_NAME.match(p.name)
            or _FALLBACK_IMAGE_NAME.match(p.name)
        )
    ]
    selected_images.sort(key=_img_sort_key)

    if not selected_images:
        return []

    try:
        from PIL import Image, ImageDraw, ImageFont
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Contact sheet generation requires Pillow (`Pillow`, a core "
            "dependency of pypdftomd). Reinstall pypdftomd or "
            "install `Pillow` in your active environment."
        ) from exc

    font = ImageFont.load_default()
    cell_padding = 10
    label_height = 20
    cell_width = thumb + 2 * cell_padding
    cell_height = thumb + label_height + 2 * cell_padding

    chunks = [
        selected_images[i : i + max_per_sheet]
        for i in range(0, len(selected_images), max_per_sheet)
    ]
    sheet_paths = [
        (out_path if out_path.suffix else out_path.with_suffix(".png"))
        if len(chunks) == 1
        else out_path.parent / f"{out_path.stem}_{idx}{out_path.suffix or '.png'}"
        for idx in range(1, len(chunks) + 1)
    ]
    for sheet_path in sheet_paths:
        _validate_contact_sheet_destination(sheet_path, pdf_path)

    make_output_directory(out_path.parent)
    generated_paths: list[Path] = []

    for sheet_path, chunk in zip(sheet_paths, chunks, strict=True):
        num_images = len(chunk)
        actual_cols = min(cols, num_images) if num_images > 0 else cols
        rows = (num_images + actual_cols - 1) // actual_cols
        sheet_w = actual_cols * cell_width
        sheet_h = rows * cell_height

        sheet = Image.new("RGB", (sheet_w, sheet_h), color=(255, 255, 255))
        draw = ImageDraw.Draw(sheet)

        for i, img_path in enumerate(chunk):
            r = i // actual_cols
            c = i % actual_cols
            cell_x0 = c * cell_width
            cell_y0 = r * cell_height

            try:
                with Image.open(img_path) as raw_img:
                    img = raw_img.convert("RGB")
                    img.thumbnail((thumb, thumb), Image.Resampling.LANCZOS)
                    tw, th = img.size

                    paste_x = cell_x0 + cell_padding + (thumb - tw) // 2
                    paste_y = cell_y0 + cell_padding + (thumb - th) // 2
                    sheet.paste(img, (paste_x, paste_y))

                    draw.rectangle(
                        [paste_x - 1, paste_y - 1, paste_x + tw, paste_y + th],
                        outline=(0, 0, 0),
                        width=1,
                    )
            except Exception:
                paste_x = cell_x0 + cell_padding
                paste_y = cell_y0 + cell_padding
                draw.rectangle(
                    [paste_x, paste_y, paste_x + thumb, paste_y + thumb],
                    outline=(200, 0, 0),
                    width=1,
                )

            label = img_path.stem
            if label.startswith("img_"):
                label = label[4:]

            try:
                bbox = draw.textbbox((0, 0), label, font=font)
                text_w = bbox[2] - bbox[0]
            except Exception:
                text_w = len(label) * 6

            text_x = cell_x0 + max(0, (cell_width - text_w) // 2)
            text_y = cell_y0 + cell_padding + thumb + 4
            draw.text((text_x, text_y), label, fill=(0, 0, 0), font=font)

        with publish_output(sheet_path) as temporary:
            sheet.save(temporary)
        generated_paths.append(sheet_path)

    return generated_paths


_RENDER_STORE_SHRINK_PAGES = 4


def _render_page_chunk(
    pdf_path: Path,
    page_chunk: list[int],
    *,
    images_output: Path,
    dpi: int,
) -> list[tuple[int, str]]:
    """Render a slice of 1-indexed PDF pages to PNGs in ``images_output``."""
    import pymupdf

    chunk_results: list[tuple[int, str]] = []
    with pymupdf.open(str(pdf_path)) as doc:
        for index, page_number in enumerate(page_chunk, start=1):
            page = doc[page_number - 1]
            pix = render_page_pixmap(page, dpi=dpi)
            img_path = images_output / source_qualified_name(
                pdf_path, f"page_{page_number:03}.png"
            )
            with publish_output(img_path) as temporary:
                pix.save(str(temporary))
            chunk_results.append((page_number, str(img_path)))
            del pix
            if index % _RENDER_STORE_SHRINK_PAGES == 0:
                pymupdf.TOOLS.store_shrink(100)
    return chunk_results


def render_page_images(
    pdf_path: Path,
    output_dir: Path,
    pages: str | None = None,
    dpi: int = 150,
    workers: int | None = None,
) -> list[Path]:
    """Render full PDF pages directly to PNG images in output_dir.

    Files are named ``<pdf-stem>_<source-id>_page_NNN.png`` so renders of
    different documents can share one directory.

    Args:
        pdf_path: Path to the input PDF file to render.
        output_dir: Directory path where rendered page PNG images will be saved.
        pages: Optional comma-separated page range string (e.g., '1-3,5'). If
            None, all pages in the PDF are rendered.
        dpi: Dots per inch resolution for rendering (default: 150).
        workers: Optional positive integer worker process count for parallel
            multi-page rendering, or None to select automatically based on
            page count, CPUs, and available memory.

    Returns:
        list[Path]: List of file paths to the rendered PNG images in ascending
            document page order.

    Raises:
        RuntimeError: If PyMuPDF (fitz) is not installed, the PDF is
            password-protected, a page exceeds the raster limit, or a render
            worker crashes during parallel rendering.
        ValueError: If ``dpi`` or ``workers`` is not a positive ``int``, or
            pages contains invalid numbers, malformed ranges, or out-of-bounds
            page numbers.
    """
    require_positive_int_dpi(dpi, "dpi")
    if workers is not None:
        require_positive_int(workers, "workers")

    try:
        import pymupdf as fitz  # pymupdf is canonical; fitz is the deprecated alias
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Page image rendering requires PyMuPDF (`pymupdf`, a core "
            "dependency of pypdftomd). Reinstall pypdftomd or "
            "install `pymupdf` in your active environment."
        ) from exc

    from pypdftomd.metadata import (
        get_pdf_metadata,
        require_unlocked_pdf,
        selected_page_numbers,
    )

    metadata = get_pdf_metadata(pdf_path, assess=False)
    require_unlocked_pdf(pdf_path, metadata)
    page_numbers = selected_page_numbers(metadata["page_count"], pages)
    with discard_new_artifacts_on_error(images_output=output_dir):
        make_output_directory(output_dir)
        rendered_paths: list[Path] = []

        if (
            len(page_numbers) > 1
            and resolve_worker_count(workers, len(page_numbers)) > 1
        ):
            results = parallel_process_pages(
                _render_page_chunk,
                pdf_path,
                page_numbers,
                workers=workers,
                worker_failure_kind="ocr_page_render_failed",
                images_output=output_dir,
                dpi=dpi,
            )
            valid_results: list[tuple[int, str]] = []
            for item in results:
                if isinstance(item, PageResult):
                    raise RuntimeError(
                        f"Page rendering worker could not load or render page {item.page_number}; "
                        "check the PDF and file access before retrying."
                    )
                valid_results.append(item)
            valid_results.sort(key=lambda pair: pair[0])
            rendered_paths = [Path(path) for _, path in valid_results]
        else:
            with fitz.open(str(pdf_path)) as doc:
                for index, page_number in enumerate(page_numbers, start=1):
                    page = doc[page_number - 1]
                    pix = render_page_pixmap(page, dpi=dpi)
                    img_path = output_dir / source_qualified_name(
                        pdf_path, f"page_{page_number:03}.png"
                    )
                    with publish_output(img_path) as temporary:
                        pix.save(str(temporary))
                    rendered_paths.append(img_path)
                    del pix
                    if index % _RENDER_STORE_SHRINK_PAGES == 0:
                        fitz.TOOLS.store_shrink(100)

    return rendered_paths


__all__ = [
    "format_image_path",
    "write_ocr_page_visual_fallback",
    "persist_page_image",
    "persist_vector_figure",
    "extract_page_images",
    "list_page_images",
    "write_contact_sheets",
    "render_page_images",
]
