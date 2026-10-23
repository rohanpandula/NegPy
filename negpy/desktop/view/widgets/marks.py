"""Frame badges: a check for a keeper, a cross for a rejected frame, an amber mark for each flag a frame can carry."""

from PyQt6.QtCore import QPoint, QRect, QRectF, Qt
from PyQt6.QtGui import QColor, QPainter, QPen, QPolygon

from negpy.desktop.view.styles.templates import with_alpha
from negpy.desktop.view.styles.theme import THEME

# Every badge on a frame sits on this chip. It is neutral, as red there would read as the selection or a failure.
CHIP_FILL = with_alpha(THEME.mark_shadow, 190)
CHIP_RING = with_alpha(THEME.mark_photo, 90)


def _chip(painter: QPainter, cx: int, cy: int, r: int) -> None:
    painter.setPen(QPen(CHIP_RING, 1))
    painter.setBrush(CHIP_FILL)
    painter.drawEllipse(QRect(cx - r, cy - r, 2 * r, 2 * r))
    painter.setBrush(Qt.BrushStyle.NoBrush)


def draw_mark_badge(painter: QPainter, img_rect: QRect | QRectF, check: bool) -> None:
    rect = img_rect.toRect() if isinstance(img_rect, QRectF) else img_rect
    r = 9
    cx, cy = rect.right() - r - 4, rect.bottom() - r - 4
    _chip(painter, cx, cy, r)
    painter.setPen(QPen(QColor(THEME.text_primary), 2, cap=Qt.PenCapStyle.RoundCap))
    if check:
        painter.drawLine(cx - 4, cy, cx - 1, cy + 3)
        painter.drawLine(cx - 1, cy + 3, cx + 4, cy - 3)
    else:
        painter.drawLine(cx - 3, cy - 3, cx + 3, cy + 3)
        painter.drawLine(cx + 3, cy - 3, cx - 3, cy + 3)


def _flag_chip(painter: QPainter, img_rect: QRect | QRectF, slot: int) -> tuple[int, int]:
    """Draw the neutral chip of the *slot*-th flag along the top right, nearest the corner first; its centre."""
    rect = img_rect.toRect() if isinstance(img_rect, QRectF) else img_rect
    r = 9
    cx, cy = rect.right() - r - 4 - slot * (2 * r + 3), rect.top() + r + 4
    _chip(painter, cx, cy, r)
    return cx, cy


def draw_crop_badge(painter: QPainter, img_rect: QRect | QRectF, slot: int = 0) -> None:
    """Auto Crop read this frame's edges weakly: two amber crop corners on the neutral chip, top right."""
    cx, cy = _flag_chip(painter, img_rect, slot)
    painter.setPen(QPen(QColor(THEME.warn_amber), 2, cap=Qt.PenCapStyle.RoundCap))
    painter.drawPolyline(QPolygon([QPoint(cx - 2, cy - 5), QPoint(cx - 2, cy + 3), QPoint(cx + 5, cy + 3)]))
    painter.drawPolyline(QPolygon([QPoint(cx - 5, cy - 3), QPoint(cx + 2, cy - 3), QPoint(cx + 2, cy + 5)]))


def draw_soft_badge(painter: QPainter, img_rect: QRect | QRectF, slot: int = 0) -> None:
    """The roll finds this frame softer than the rest: a sharp amber dot in a fading ring, a point out of focus."""
    cx, cy = _flag_chip(painter, img_rect, slot)
    painter.setPen(QPen(with_alpha(THEME.warn_amber, 120), 2))
    painter.drawEllipse(QPoint(cx, cy), 5, 5)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(THEME.warn_amber))
    painter.drawEllipse(QPoint(cx, cy), 2, 2)
    painter.setBrush(Qt.BrushStyle.NoBrush)


def draw_clipped_badge(painter: QPainter, img_rect: QRect | QRectF, slot: int = 0) -> None:
    """An exposure of this scan clipped at capture: an amber ring filled on its right half, a highlight with no detail left."""
    cx, cy = _flag_chip(painter, img_rect, slot)
    painter.setPen(QPen(QColor(THEME.warn_amber), 2))
    painter.drawEllipse(QPoint(cx, cy), 5, 5)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(THEME.warn_amber))
    painter.drawPie(QRect(cx - 5, cy - 5, 10, 10), 90 * 16, -180 * 16)
    painter.setBrush(Qt.BrushStyle.NoBrush)


def draw_convert_failed_badge(painter: QPainter, img_rect: QRect | QRectF, slot: int = 0) -> None:
    """Keep could not convert this frame and left its RAW files: an amber exclamation mark on the neutral chip."""
    cx, cy = _flag_chip(painter, img_rect, slot)
    painter.setPen(QPen(QColor(THEME.warn_amber), 2, cap=Qt.PenCapStyle.RoundCap))
    painter.drawLine(cx, cy - 5, cx, cy + 1)
    painter.drawPoint(cx, cy + 5)


# Each flag a frame can carry: its key on the asset (DesktopSessionManager.sync_frame_flags sets it) and its badge. The
# strip draws those a frame has side by side, in this order, from the top right corner in.
FRAME_BADGES = (
    ("crop_uncertain", draw_crop_badge),
    ("soft", draw_soft_badge),
    ("clipped", draw_clipped_badge),
    ("convert_failed", draw_convert_failed_badge),
)
