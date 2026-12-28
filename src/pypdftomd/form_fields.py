"""Read visible AcroForm widgets and match text spans to interactive form fields."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pypdftomd.geometry import BBox

FormWidgetKind = Literal[
    "text",
    "checkbox",
    "radio",
    "combobox",
    "listbox",
    "button",
    "signature",
    "other",
]

_WIDGET_CENTER_PADDING_PT: Final[float] = 1.5
_HIDDEN_ANNOT_MASK: Final[int] = 2 | 32  # PDF_ANNOT_IS_HIDDEN | PDF_ANNOT_IS_NO_VIEW
_PASSWORD_FIELD_FLAG: Final[int] = 1 << 13  # PDF_TX_FIELD_IS_PASSWORD
_MAX_XREF_HOPS: Final[int] = 4


@dataclass(frozen=True, slots=True)
class FormWidget:
    """One visible AcroForm widget on a PDF page in unrotated CropBox-relative coordinates.

    ``checked`` is a boolean for checkbox and radio widgets and ``None`` for
    other widget kinds. ``is_password`` marks password text fields whose
    cleartext value must never be emitted.
    """

    id: int
    bbox: BBox
    kind: FormWidgetKind
    value: str = ""
    checked: bool | None = None
    is_password: bool = False


def _resolve_widget_xref_key(
    document: Any, xref: int, key: str
) -> tuple[str, str] | None:
    """Read ``key`` from ``xref``, dereferencing indirect PDF object chains."""
    if document is None or xref <= 0:
        return None
    xref_get_key = getattr(document, "xref_get_key", None)
    if xref_get_key is None:
        return None
    try:
        key_type, raw = xref_get_key(xref, key)
    except Exception:
        return None
    if key_type != "xref":
        return (str(key_type), str(raw)) if isinstance(raw, str) else None
    xref_object = getattr(document, "xref_object", None)
    if xref_object is None or not isinstance(raw, str):
        return None
    current = raw.strip()
    for _ in range(_MAX_XREF_HOPS):
        parts = current.split()
        if len(parts) != 3 or parts[2] != "R":
            break
        try:
            target_xref = int(parts[0])
        except ValueError:
            return None
        if target_xref <= 0:
            return None
        try:
            resolved = xref_object(target_xref, compressed=False)
        except TypeError:
            try:
                resolved = xref_object(target_xref)
            except Exception:
                return None
        except Exception:
            return None
        if not isinstance(resolved, str):
            return None
        current = resolved.strip()
    if not current:
        return None
    if current.startswith("/"):
        return ("name", current)
    try:
        int(current)
    except ValueError:
        return None
    return ("int", current)


def _widget_annot_flags(document: Any, xref: int) -> int:
    """Return the PDF annotation ``/F`` bitmask for ``xref``, or 0 when unavailable."""
    resolved = _resolve_widget_xref_key(document, xref, "F")
    if resolved is None:
        return 0
    key_type, raw = resolved
    if key_type == "int":
        try:
            return int(raw)
        except ValueError:
            return 0
    return 0


def _widget_appearance_state(document: Any, xref: int) -> str | None:
    """Return the widget's PDF ``/AS`` name without a leading slash, or ``None``."""
    resolved = _resolve_widget_xref_key(document, xref, "AS")
    if resolved is None:
        return None
    key_type, raw = resolved
    if key_type == "name" and isinstance(raw, str):
        return raw.lstrip("/")
    return None


def _is_checked(widget: Any, document: Any, xref: int) -> bool:
    """Return whether a checkbox or radio widget is currently selected."""
    appearance = _widget_appearance_state(document, xref)
    if appearance is not None:
        return bool(appearance) and appearance.lower() != "off"
    value = getattr(widget, "field_value", None)
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    text = str(value).strip()
    return bool(text) and text.lower() != "off"


def _classify_widget_type(field_type: int, pymupdf_mod: Any) -> FormWidgetKind:
    """Map a PyMuPDF widget type integer to a :data:`FormWidgetKind`."""
    if field_type == getattr(pymupdf_mod, "PDF_WIDGET_TYPE_TEXT", 7):
        return "text"
    if field_type == getattr(pymupdf_mod, "PDF_WIDGET_TYPE_CHECKBOX", 2):
        return "checkbox"
    if field_type == getattr(pymupdf_mod, "PDF_WIDGET_TYPE_RADIOBUTTON", 5):
        return "radio"
    if field_type == getattr(pymupdf_mod, "PDF_WIDGET_TYPE_COMBOBOX", 3):
        return "combobox"
    if field_type == getattr(pymupdf_mod, "PDF_WIDGET_TYPE_LISTBOX", 4):
        return "listbox"
    if field_type == getattr(pymupdf_mod, "PDF_WIDGET_TYPE_BUTTON", 1):
        return "button"
    if field_type == getattr(pymupdf_mod, "PDF_WIDGET_TYPE_SIGNATURE", 6):
        return "signature"
    return "other"


def _overlaps_page(bbox: BBox, page_rect: BBox) -> bool:
    """Return whether ``bbox`` has positive area and intersects ``page_rect``."""
    x0, y0, x1, y1 = bbox
    if x1 <= x0 or y1 <= y0:
        return False
    px0, py0, px1, py1 = page_rect
    return x1 > px0 and x0 < px1 and y1 > py0 and y0 < py1


def read_form_widgets(page: Any, document: Any = None) -> tuple[FormWidget, ...]:
    """Read visible AcroForm widgets on ``page`` in unrotated CropBox-relative coordinates.

    Skips widgets marked hidden or no-view in ``/F``, widgets with malformed
    attributes, and widgets with empty or off-page rectangles. Returns an empty
    tuple when the page exposes no widgets or cannot be inspected.
    """
    widgets_fn = getattr(page, "widgets", None)
    if widgets_fn is None:
        return ()
    try:
        raw_widgets = list(widgets_fn() or ())
    except Exception:
        return ()
    if not raw_widgets:
        return ()

    import pymupdf

    # In PyMuPDF, widget.rect and rawdict span bboxes are in unrotated
    # CropBox-relative coordinates, whereas page.rect has /Rotate applied.
    # Clip against unrotated cropbox dimensions when available so rotated
    # pages do not drop valid widgets or miss password cleartext suppression.
    page_rect: BBox | None = None
    cropbox = getattr(page, "cropbox", None)
    if cropbox is not None:
        try:
            page_rect = (0.0, 0.0, float(cropbox.width), float(cropbox.height))
        except (TypeError, ValueError, AttributeError):
            page_rect = None
    if page_rect is None:
        raw_page_rect = getattr(page, "rect", None)
        if raw_page_rect is not None:
            try:
                page_rect = (
                    float(raw_page_rect.x0),
                    float(raw_page_rect.y0),
                    float(raw_page_rect.x1),
                    float(raw_page_rect.y1),
                )
            except (TypeError, ValueError, AttributeError):
                page_rect = None

    result: list[FormWidget] = []
    for raw in raw_widgets:
        rect = getattr(raw, "rect", None)
        if rect is None:
            continue
        try:
            bbox: BBox = (
                float(rect.x0),
                float(rect.y0),
                float(rect.x1),
                float(rect.y1),
            )
            xref = int(getattr(raw, "xref", 0) or 0)
            field_type = int(getattr(raw, "field_type", 0) or 0)
            field_flags = int(getattr(raw, "field_flags", 0) or 0)
        except (TypeError, ValueError, AttributeError):
            continue
        if page_rect is not None and not _overlaps_page(bbox, page_rect):
            continue
        if page_rect is None and (bbox[2] <= bbox[0] or bbox[3] <= bbox[1]):
            continue
        if _widget_annot_flags(document, xref) & _HIDDEN_ANNOT_MASK:
            continue
        kind = _classify_widget_type(field_type, pymupdf)
        is_password = kind == "text" and bool(field_flags & _PASSWORD_FIELD_FLAG)
        checked: bool | None = (
            _is_checked(raw, document, xref) if kind in ("checkbox", "radio") else None
        )
        raw_value = getattr(raw, "field_value", None)
        value = (
            ""
            if raw_value is None or is_password or kind in ("checkbox", "radio")
            else str(raw_value).strip()
        )
        result.append(
            FormWidget(
                id=len(result),
                bbox=bbox,
                kind=kind,
                value=value,
                checked=checked,
                is_password=is_password,
            )
        )
    return tuple(result)


def match_form_widget(
    bbox: BBox,
    widgets: Sequence[FormWidget],
    *,
    padding: float = _WIDGET_CENTER_PADDING_PT,
) -> FormWidget | None:
    """Return the first form widget containing the center of ``bbox``, or ``None``."""
    if not widgets:
        return None
    cx = (bbox[0] + bbox[2]) * 0.5
    cy = (bbox[1] + bbox[3]) * 0.5
    for widget in widgets:
        x0, y0, x1, y1 = widget.bbox
        if x0 - padding <= cx <= x1 + padding and y0 - padding <= cy <= y1 + padding:
            return widget
    return None


def checkbox_marker(checked: bool) -> str:
    """Return the Markdown checkbox token for a boolean toggle state."""
    return "[x]" if checked else "[ ]"


__all__ = [
    "FormWidget",
    "FormWidgetKind",
    "checkbox_marker",
    "match_form_widget",
    "read_form_widgets",
]
