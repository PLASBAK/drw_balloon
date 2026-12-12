from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QSpinBox,
    QTreeWidget,
)

from locales import LocaleManager


class PageImportDialog(QDialog):
    def __init__(self, loc: LocaleManager, total_pages: int, is_pdf: bool, parent=None):
        super().__init__(parent)
        self.setWindowTitle(loc.tr("dlg.import.title"))
        layout = QFormLayout(self)

        self.page_spin = QSpinBox()
        self.page_spin.setRange(1, max(1, total_pages))
        self.page_spin.setValue(1)
        layout.addRow(loc.tr("dlg.import.page", total=total_pages), self.page_spin)

        self.dpi_combo = None
        if is_pdf:
            self.dpi_combo = QComboBox()
            for dpi in [100, 150, 200, 300, 400]:
                self.dpi_combo.addItem(f"{dpi} DPI", dpi)
            self.dpi_combo.setCurrentIndex(1)  # Výchozí 150 DPI
            layout.addRow(loc.tr("dlg.import.dpi"), self.dpi_combo)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def selected_page_index(self) -> int:
        return self.page_spin.value() - 1

    def selected_dpi(self) -> int:
        return self.dpi_combo.currentData() if self.dpi_combo else 150


class ChangeDpiDialog(QDialog):
    def __init__(self, loc: LocaleManager, current_w: int, current_h: int, current_dpi: int, is_pdf: bool, parent=None):
        super().__init__(parent)
        self.setWindowTitle(loc.tr("dlg.dpi.title"))
        self.current_w = current_w
        self.current_h = current_h
        self.current_dpi = current_dpi

        layout = QFormLayout(self)

        src_type = loc.tr("dlg.dpi.type_pdf") if is_pdf else loc.tr("dlg.dpi.type_raster")
        layout.addRow(loc.tr("dlg.dpi.type"), QLabel(src_type))
        layout.addRow(loc.tr("dlg.dpi.cur_size"), QLabel(f"{current_w} × {current_h} px ({current_dpi} DPI)"))

        self.dpi_spin = QSpinBox()
        self.dpi_spin.setRange(36, 1200)
        self.dpi_spin.setValue(current_dpi)
        self.dpi_spin.setSuffix(" DPI")
        layout.addRow(loc.tr("dlg.dpi.new_dpi"), self.dpi_spin)

        self.new_size_lbl = QLabel(f"{current_w} × {current_h} px")
        layout.addRow(loc.tr("dlg.dpi.new_size"), self.new_size_lbl)

        self.scale_markers_cb = QCheckBox(loc.tr("dlg.dpi.scale_markers"))
        self.scale_markers_cb.setChecked(True)
        layout.addRow(self.scale_markers_cb)

        self.dpi_spin.valueChanged.connect(self._update_preview)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def _update_preview(self, new_dpi: int):
        ratio = new_dpi / float(self.current_dpi)
        nw = max(1, int(round(self.current_w * ratio)))
        nh = max(1, int(round(self.current_h * ratio)))
        self.new_size_lbl.setText(f"{nw} × {nh} px")


class LayerTreeWidget(QTreeWidget):
    """Strom vrstev podporující přetahování značek mezi vrstvami."""

    markersDroppedToLayer = Signal(list, str)  # ([MarkerItem, ...], target_layer_id)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setHeaderHidden(True)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.setDropIndicatorShown(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.setExpandsOnDoubleClick(False)

    def dragMoveEvent(self, event):
        target = self.itemAt(event.position().toPoint())
        if target is None:
            event.ignore()
            return
        data = target.data(0, Qt.ItemDataRole.UserRole)
        if not isinstance(data, tuple):
            event.ignore()
            return
        if data[0] in ("layer", "marker"):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        target = self.itemAt(event.position().toPoint())
        if target is None:
            event.ignore()
            return
        data = target.data(0, Qt.ItemDataRole.UserRole)
        if not isinstance(data, tuple):
            event.ignore()
            return

        if data[0] == "layer":
            target_layer_id = data[1]
        elif data[0] == "marker" and target.parent() is not None:
            pdata = target.parent().data(0, Qt.ItemDataRole.UserRole)
            target_layer_id = pdata[1] if isinstance(pdata, tuple) and pdata[0] == "layer" else ""
        else:
            event.ignore()
            return

        dropped_markers = []
        for sel_item in self.selectedItems():
            sdata = sel_item.data(0, Qt.ItemDataRole.UserRole)
            if isinstance(sdata, tuple) and sdata[0] == "marker":
                dropped_markers.append(sdata[1])

        event.ignore()
        if dropped_markers and target_layer_id:
            self.markersDroppedToLayer.emit(dropped_markers, target_layer_id)
