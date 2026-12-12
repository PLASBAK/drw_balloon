from contextlib import contextmanager
import io
import json
from pathlib import Path
import zipfile

from PIL import Image
import pypdfium2 as pdfium
from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QMarginsF, QRect, QRectF, QSizeF, Qt
from PySide6.QtGui import QImage, QPageSize, QPainter, QPdfWriter, QPixmap
from PySide6.QtWidgets import QDialog, QGraphicsItem, QGraphicsScene, QWidget

from locales import LocaleManager
from widgets import PageImportDialog


def render_pdf_page(
    pdf_bytes: bytes, page_idx: int, dpi: int, rotation: int, crop_norm: tuple | None
) -> QPixmap:
    doc = pdfium.PdfDocument(pdf_bytes)
    try:
        page = doc[page_idx]
        total_cw = (page.get_rotation() + rotation) % 360
        bitmap = page.render(scale=dpi / 72.0, rotation=total_cw)
        pil_img = bitmap.to_pil().convert("RGB")
        raw = pil_img.tobytes("raw", "RGB")
        qimg = QImage(
            raw, pil_img.width, pil_img.height, pil_img.width * 3, QImage.Format.Format_RGB888
        ).copy()
        pil_img.close()

        if crop_norm is not None:
            nx, ny, nw, nh = crop_norm
            w, h = qimg.width(), qimg.height()
            rect = QRect(
                max(0, int(round(nx * w))),
                max(0, int(round(ny * h))),
                max(1, int(round(nw * w))),
                max(1, int(round(nh * h))),
            ).intersected(QRect(0, 0, w, h))
            if rect.width() >= 1 and rect.height() >= 1:
                qimg = qimg.copy(rect)

        return QPixmap.fromImage(qimg)
    finally:
        doc.close()


def load_raster_or_pdf_file(path: str, loc: LocaleManager, parent: QWidget | None = None) -> dict | None:
    p = Path(path)
    ext = p.suffix.lower()
    pdf_bytes: bytes | None = None
    pdf_page_idx = 0
    dpi = 150

    if ext == ".pdf":
        pdf_bytes = p.read_bytes()
        doc = pdfium.PdfDocument(pdf_bytes)
        total = len(doc)
        doc.close()
        dlg = PageImportDialog(loc, total, is_pdf=True, parent=parent)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return None
        pdf_page_idx = dlg.selected_page_index()
        dpi = dlg.selected_dpi()
        pixmap = render_pdf_page(pdf_bytes, pdf_page_idx, dpi, 0, None)
    else:
        img = Image.open(path)
        total = getattr(img, "n_frames", 1)
        page_idx = 0
        if total > 1:
            dlg = PageImportDialog(loc, total, is_pdf=False, parent=parent)
            if dlg.exec() != QDialog.DialogCode.Accepted:
                img.close()
                return None
            page_idx = dlg.selected_page_index()
        img.seek(page_idx)
        dpi_info = img.info.get("dpi")
        if isinstance(dpi_info, tuple) and len(dpi_info) >= 1 and dpi_info[0] > 10:
            dpi = int(round(dpi_info[0]))
        rgba = img.convert("RGBA")
        data = rgba.tobytes("raw", "RGBA")
        qimg = QImage(
            data, rgba.width, rgba.height, rgba.width * 4, QImage.Format.Format_RGBA8888
        ).copy()
        img.close()
        pixmap = QPixmap.fromImage(qimg)

    return {
        "pixmap": pixmap,
        "dpi": dpi,
        "pdf_bytes": pdf_bytes,
        "pdf_page_index": pdf_page_idx,
        "pdf_rotation": 0,
        "pdf_crop_norm": None,
        "source_filename": p.name,
        "source_stem": p.stem,
        "source_dir": str(p.parent),
    }


def save_bproj_archive(path: str, bg_pixmap: QPixmap, pdf_bytes: bytes | None, meta: dict):
    qimg = bg_pixmap.toImage()
    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    ok = qimg.save(buf, "PNG")
    buf.close()
    png_bytes = bytes(buf.data())
    if not ok or not png_bytes:
        raise RuntimeError("Failed to encode background image to PNG.")

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("background.png", png_bytes)
        if pdf_bytes is not None:
            zf.writestr("source.pdf", pdf_bytes)
        zf.writestr("annotations.json", json.dumps(meta, ensure_ascii=False, indent=2))


def load_bproj_archive(path: str) -> tuple[QPixmap, dict, bytes | None]:
    with zipfile.ZipFile(path, "r") as zf:
        names = zf.namelist()
        png_bytes = zf.read("background.png") if "background.png" in names else b""
        meta = json.loads(zf.read("annotations.json").decode("utf-8"))
        pdf_bytes = zf.read("source.pdf") if "source.pdf" in names else None

    qimg = QImage.fromData(QByteArray(png_bytes)) if png_bytes else QImage()
    if qimg.isNull() and png_bytes:
        pil_img = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
        raw = pil_img.tobytes("raw", "RGBA")
        qimg = QImage(
            raw, pil_img.width, pil_img.height, pil_img.width * 4, QImage.Format.Format_RGBA8888
        ).copy()
        pil_img.close()

    pixmap = QPixmap.fromImage(qimg) if not qimg.isNull() else QPixmap()
    if pixmap.isNull() and pdf_bytes is not None:
        raw_crop = meta.get("pdf_crop_norm")
        pixmap = render_pdf_page(
            pdf_bytes,
            int(meta.get("pdf_page_index", 0)),
            int(meta.get("bg_dpi", 150)),
            int(meta.get("pdf_rotation", 0)),
            tuple(raw_crop) if raw_crop else None,
        )
    if pixmap.isNull():
        raise RuntimeError("Background image in .bproj archive is empty or invalid.")

    return pixmap, meta, pdf_bytes


@contextmanager
def _clean_scene_for_render(
    scene: QGraphicsScene,
    ghost_item: QGraphicsItem,
    crop_item: QGraphicsItem | None,
    debug_item: QGraphicsItem | None = None,
):
    selected_backup = scene.selectedItems()
    scene.clearSelection()
    ghost_was_visible = ghost_item.isVisible()
    ghost_item.setVisible(False)
    crop_was_visible = crop_item.isVisible() if crop_item else False
    if crop_item:
        crop_item.setVisible(False)
    debug_was_visible = debug_item.isVisible() if debug_item else False
    if debug_item:
        debug_item.setVisible(False)

    try:
        yield
    finally:
        for item in selected_backup:
            item.setSelected(True)
        ghost_item.setVisible(ghost_was_visible)
        if crop_item:
            crop_item.setVisible(crop_was_visible)
        if debug_item:
            debug_item.setVisible(debug_was_visible)


def render_scene_to_image(
    scene: QGraphicsScene,
    bg_pixmap: QPixmap,
    ghost_item: QGraphicsItem,
    crop_item: QGraphicsItem | None,
    debug_item: QGraphicsItem | None = None,
) -> QImage:
    w = bg_pixmap.width()
    h = bg_pixmap.height()
    source_rect = QRectF(0.0, 0.0, float(w), float(h))

    with _clean_scene_for_render(scene, ghost_item, crop_item, debug_item):
        image = QImage(w, h, QImage.Format.Format_ARGB32)
        image.fill(Qt.GlobalColor.white)
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        scene.render(painter, source_rect, source_rect)
        painter.end()
        return image


def export_scene_to_file(
    scene: QGraphicsScene,
    bg_pixmap: QPixmap,
    bg_dpi: int,
    path: str,
    ext: str,
    ghost_item: QGraphicsItem,
    crop_item: QGraphicsItem | None,
    debug_item: QGraphicsItem | None = None,
):
    w = bg_pixmap.width()
    h = bg_pixmap.height()
    source_rect = QRectF(0.0, 0.0, float(w), float(h))

    with _clean_scene_for_render(scene, ghost_item, crop_item, debug_item):
        if ext == ".pdf":
            writer = QPdfWriter(path)
            writer.setResolution(bg_dpi)
            w_pt = float(w) * 72.0 / float(bg_dpi)
            h_pt = float(h) * 72.0 / float(bg_dpi)
            writer.setPageSize(QPageSize(QSizeF(w_pt, h_pt), QPageSize.Unit.Point))
            writer.setPageMargins(QMarginsF(0.0, 0.0, 0.0, 0.0))
            painter = QPainter(writer)
            target_rect = QRectF(0.0, 0.0, float(writer.width()), float(writer.height()))
            scene.render(painter, target_rect, source_rect)
            painter.end()
        else:
            image = QImage(w, h, QImage.Format.Format_ARGB32)
            image.fill(Qt.GlobalColor.white)
            painter = QPainter(image)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            scene.render(painter, source_rect, source_rect)
            painter.end()

            if ext in (".tif", ".tiff"):
                buf = QBuffer()
                buf.open(QIODevice.OpenModeFlag.WriteOnly)
                image.save(buf, "PNG")
                buf.close()
                pil_img = Image.open(io.BytesIO(bytes(buf.data()))).convert("RGB")
                pil_img.save(path, format="TIFF", compression="tiff_lzw", dpi=(bg_dpi, bg_dpi))
            elif ext in (".jpg", ".jpeg"):
                image.save(path, "JPEG", 95)
            else:
                image.save(path, "PNG")