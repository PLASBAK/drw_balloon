import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetricsF, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QGraphicsItem, QStyleOptionGraphicsItem

from geometry import build_marker_geometry, paint_marker
from dimension_detector import DetectedDimension


class MarkerItem(QGraphicsItem):
    """Editovatelný vektorový objekt značky na plátně."""

    def __init__(
        self,
        text: str = "1",
        diameter: float = 36.0,
        angle: int | None = 45,
        border_color: str = "#E51C23",
        fill_color: str = "#FFFFFF",
        text_color: str = "#000000",
        layer_id: str = "",
    ):
        super().__init__()
        self.text = text
        self.diameter = float(diameter)
        self.angle: int | None = None if angle is None else (int(angle) % 360)
        self.border_color = QColor(border_color)
        self.fill_color = QColor(fill_color)
        self.text_color = QColor(text_color)
        self.layer_id = layer_id

        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
            | QGraphicsItem.GraphicsItemFlag.ItemIsMovable
            | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges
        )
        self.setZValue(10.0)
        self._outer_path = QPainterPath()
        self._circle_center_local = QPointF()
        self._bounds = QRectF()
        self._rebuild_geometry()

    def _rebuild_geometry(self):
        self.prepareGeometryChange()
        self._outer_path, self._circle_center_local, _ = build_marker_geometry(self.diameter, self.angle)
        self._bounds = self._outer_path.boundingRect().adjusted(-4.0, -4.0, 4.0, 4.0)

    def circle_center_scene(self) -> QPointF:
        return self.pos() + self._circle_center_local

    def pos_for_circle_center(self, target_center_scene: QPointF) -> QPointF:
        return target_center_scene - self._circle_center_local

    def get_state(self) -> dict:
        return {
            "x": float(self.pos().x()),
            "y": float(self.pos().y()),
            "text": self.text,
            "diameter": float(self.diameter),
            "angle": self.angle,
            "border_color": self.border_color.name(),
            "fill_color": self.fill_color.name(),
            "text_color": self.text_color.name(),
            "layer_id": self.layer_id,
        }

    def apply_state(self, state: dict):
        if "x" in state and "y" in state:
            self.setPos(float(state["x"]), float(state["y"]))
        if "text" in state:
            self.text = str(state["text"])
        if "diameter" in state:
            self.diameter = float(state["diameter"])
        if "angle" in state:
            ang = state["angle"]
            self.angle = None if ang is None else (int(ang) % 360)
        if "border_color" in state:
            self.border_color = QColor(state["border_color"])
        if "fill_color" in state:
            self.fill_color = QColor(state["fill_color"])
        if "text_color" in state:
            self.text_color = QColor(state["text_color"])
        if "layer_id" in state:
            self.layer_id = str(state["layer_id"])
        self._rebuild_geometry()
        self.update()

    def boundingRect(self) -> QRectF:
        return self._bounds

    def shape(self) -> QPainterPath:
        return self._outer_path

    def paint(self, painter: QPainter, option: QStyleOptionGraphicsItem, widget=None):
        paint_marker(
            painter,
            self.diameter,
            self.angle,
            self.text,
            self.border_color,
            self.fill_color,
            self.text_color,
            opacity=1.0,
        )
        if self.isSelected():
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            sel_pen = QPen(QColor("#0078D7"), 1.5, Qt.PenStyle.DashLine)
            sel_pen.setCosmetic(True)
            painter.setPen(sel_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(self._outer_path)
            painter.setBrush(QBrush(QColor("#0078D7")))
            painter.drawEllipse(QPointF(0.0, 0.0), 2.5, 2.5)
            painter.restore()


class GhostPreviewItem(QGraphicsItem):
    """Poloprůhledný náhled značky pod kurzorem před vložením."""

    def __init__(self):
        super().__init__()
        self.text = "01"
        self.diameter = 36.0
        self.angle: int | None = 45
        self.border_color = QColor("#E51C23")
        self.fill_color = QColor("#FFFFFF")
        self.text_color = QColor("#000000")
        self.setZValue(1000.0)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self._bounds = QRectF()
        self.sync_props(self.text, self.diameter, self.angle, self.border_color, self.fill_color, self.text_color)

    def sync_props(self, text, diameter, angle, border_color, fill_color, text_color):
        self.prepareGeometryChange()
        self.text = text
        self.diameter = float(diameter)
        self.angle = None if angle is None else (int(angle) % 360)
        self.border_color = QColor(border_color)
        self.fill_color = QColor(fill_color)
        self.text_color = QColor(text_color)
        outer_path, _, _ = build_marker_geometry(self.diameter, self.angle)
        self._bounds = outer_path.boundingRect().adjusted(-4.0, -4.0, 4.0, 4.0)
        self.update()

    def boundingRect(self) -> QRectF:
        return self._bounds

    def paint(self, painter: QPainter, option: QStyleOptionGraphicsItem, widget=None):
        paint_marker(
            painter,
            self.diameter,
            self.angle,
            self.text,
            self.border_color,
            self.fill_color,
            self.text_color,
            opacity=0.6,
        )


class CropOverlayItem(QGraphicsItem):
    """Interaktivní rámeček pro ořez podkladového výkresu."""

    def __init__(self, scene_rect: QRectF):
        super().__init__()
        self.setZValue(900.0)
        self._scene_rect = QRectF(scene_rect)
        margin_x = scene_rect.width() * 0.1
        margin_y = scene_rect.height() * 0.1
        self.crop_rect = scene_rect.adjusted(margin_x, margin_y, -margin_x, -margin_y)

    def set_crop_rect(self, rect: QRectF):
        self.prepareGeometryChange()
        self.crop_rect = rect.intersected(self._scene_rect)
        self.update()

    def boundingRect(self) -> QRectF:
        return self._scene_rect

    def get_handles(self) -> dict[str, QPointF]:
        r = self.crop_rect
        return {
            "tl": r.topLeft(),
            "t": QPointF(r.center().x(), r.top()),
            "tr": r.topRight(),
            "r": QPointF(r.right(), r.center().y()),
            "br": r.bottomRight(),
            "b": QPointF(r.center().x(), r.bottom()),
            "bl": r.bottomLeft(),
            "l": QPointF(r.left(), r.center().y()),
        }

    def hit_test(self, pos: QPointF, tolerance: float) -> str:
        for name, pt in self.get_handles().items():
            if math.hypot(pos.x() - pt.x(), pos.y() - pt.y()) <= tolerance:
                return name
        if self.crop_rect.contains(pos):
            return "move"
        return "new"

    def paint(self, painter: QPainter, option: QStyleOptionGraphicsItem, widget=None):
        painter.save()
        full_path = QPainterPath()
        full_path.addRect(self._scene_rect)
        crop_path = QPainterPath()
        crop_path.addRect(self.crop_rect)
        outside = full_path.subtracted(crop_path)
        painter.fillPath(outside, QColor(0, 0, 0, 125))

        pen = QPen(QColor("#00A2E8"), 2.0, Qt.PenStyle.DashLine)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(self.crop_rect)

        lod = option.levelOfDetailFromTransform(painter.worldTransform())
        hs = 5.0 / max(lod, 0.05)
        painter.setPen(QPen(QColor("#005A9E"), 0))
        painter.setBrush(QBrush(QColor("#FFFFFF")))
        for pt in self.get_handles().values():
            painter.drawRect(QRectF(pt.x() - hs, pt.y() - hs, hs * 2.0, hs * 2.0))

        painter.restore()


class DebugDetectionsOverlayItem(QGraphicsItem):
    """Debug vrstva zobrazující detekované bounding boxy kót, tolerancí a GD&T na plátně."""

    _KIND_COLORS: dict[str, tuple[QColor, QColor]] = {
        "dimension": (QColor(0, 120, 215, 42), QColor("#0078D7")),
        "gdt": (QColor(142, 36, 170, 48), QColor("#8E24AA")),
        "thread": (QColor(27, 138, 75, 42), QColor("#1B8A4B")),
        "surface": (QColor(230, 126, 0, 42), QColor("#E67E00")),
        "chamfer": (QColor(0, 137, 150, 42), QColor("#008996")),
    }

    def __init__(self):
        super().__init__()
        self.setZValue(850.0)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self._detections: list[DetectedDimension] = []
        self._hovered_uid: str | None = None
        self._bounds = QRectF()

    def set_detections(self, detections: list[DetectedDimension]):
        self.prepareGeometryChange()
        self._detections = list(detections)
        self._hovered_uid = None
        bounds = QRectF()
        for det in self._detections:
            x, y, w, h = det.rect
            bounds = bounds.united(QRectF(x - 6.0, y - 28.0, w + 240.0, h + 36.0))
        self._bounds = bounds
        self.update()

    def set_hovered_uid(self, uid: str | None):
        if self._hovered_uid != uid:
            self._hovered_uid = uid
            self.update()

    def hit_test(self, pos: QPointF, pad: float = 3.0) -> DetectedDimension | None:
        """Vrátí nejmenší detekci pod kurzorem (pro hover zvýraznění a kliknutí)."""
        best: DetectedDimension | None = None
        best_area = 1e18
        for det in self._detections:
            x, y, w, h = det.rect
            r = QRectF(x - pad, y - pad, w + 2.0 * pad, h + 2.0 * pad)
            if r.contains(pos):
                area = w * h
                if area < best_area:
                    best_area = area
                    best = det
        return best

    def detections(self) -> list[DetectedDimension]:
        return self._detections

    def boundingRect(self) -> QRectF:
        return self._bounds

    def _paint_single(
        self,
        painter: QPainter,
        det: DetectedDimension,
        inv_lod: float,
        fm: QFontMetricsF,
        is_hovered: bool,
    ):
        fill_c, stroke_c = self._KIND_COLORS.get(
            det.kind, (QColor(0, 120, 215, 42), QColor("#0078D7"))
        )
        if is_hovered:
            fill_c = QColor(stroke_c.red(), stroke_c.green(), stroke_c.blue(), 95)

        x, y, w, h = det.rect
        box = QRectF(x, y, w, h)

        pen = QPen(stroke_c, 3.0 if is_hovered else 1.8)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(QBrush(fill_c))
        painter.drawRect(box)

        if det.tol_upper or det.tol_lower:
            tol_part = f" [{det.tol_upper} / {det.tol_lower}]" if det.tol_lower else f" [{det.tol_upper}]"
        else:
            tol_part = ""

        conf_pct = f" {det.confidence * 100:.0f}%"
        if is_hovered:
            tag = f"{det.nominal}{tol_part} ({det.zone}) | {det.source.upper()}{conf_pct}"
        else:
            tag = f"{det.nominal}{tol_part} ({det.zone}){conf_pct}"

        pad_x = 4.0 * inv_lod
        pad_y = 1.5 * inv_lod
        tw = fm.horizontalAdvance(tag) + 2.0 * pad_x
        th = fm.height() + 2.0 * pad_y
        tag_y = y - th - 1.5 * inv_lod
        if tag_y < 0.0:
            tag_y = y + h + 1.5 * inv_lod
        tag_rect = QRectF(x, tag_y, tw, th)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(stroke_c))
        painter.drawRoundedRect(tag_rect, 2.5 * inv_lod, 2.5 * inv_lod)

        painter.setPen(QPen(QColor("#FFFFFF")))
        painter.drawText(tag_rect, Qt.AlignmentFlag.AlignCenter, tag)

    def paint(self, painter: QPainter, option: QStyleOptionGraphicsItem, widget=None):
        if not self._detections:
            return

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        lod = option.levelOfDetailFromTransform(painter.worldTransform())
        inv_lod = 1.0 / max(lod, 0.15)

        font = QFont("Segoe UI", 8)
        font.setBold(True)
        font.setPointSizeF(8.0 * inv_lod)
        painter.setFont(font)
        fm = QFontMetricsF(font)

        hovered_det: DetectedDimension | None = None
        for det in self._detections:
            if det.uid == self._hovered_uid:
                hovered_det = det
                continue
            self._paint_single(painter, det, inv_lod, fm, is_hovered=False)

        if hovered_det is not None:
            self._paint_single(painter, hovered_det, inv_lod, fm, is_hovered=True)

        painter.restore()