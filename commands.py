from typing import TYPE_CHECKING

from PySide6.QtCore import QPointF
from PySide6.QtGui import QUndoCommand

from items import MarkerItem

if TYPE_CHECKING:
    from main_window import MainWindow


class AddMarkerCommand(QUndoCommand):
    def __init__(self, window: "MainWindow", item: MarkerItem):
        super().__init__(window.tr("cmd.add_marker", text=item.text))
        self.window = window
        self.item = item

    def redo(self):
        if self.item.scene() is None:
            self.window.scene.addItem(self.item)
        self.window.ensure_layer_visible(self.item.layer_id)
        self.item.setVisible(True)
        self.window.refresh_layer_tree()

    def undo(self):
        self.item.setSelected(False)
        if self.item.scene() is not None:
            self.window.scene.removeItem(self.item)
        self.window.refresh_layer_tree()


class DeleteMarkersCommand(QUndoCommand):
    def __init__(self, window: "MainWindow", items: list[MarkerItem]):
        super().__init__(window.tr("cmd.delete_markers", count=len(items)))
        self.window = window
        self.items = list(items)

    def redo(self):
        for item in self.items:
            item.setSelected(False)
            if item.scene() is not None:
                self.window.scene.removeItem(item)
        self.window.refresh_layer_tree()

    def undo(self):
        for item in self.items:
            if item.scene() is None:
                self.window.scene.addItem(item)
            item.setVisible(self.window.is_layer_visible(item.layer_id))
        self.window.refresh_layer_tree()


class MoveMarkersCommand(QUndoCommand):
    def __init__(self, window: "MainWindow", moves: list[tuple[MarkerItem, QPointF, QPointF]], merge_id: int = -1):
        super().__init__(window.tr("cmd.move_markers"))
        self.moves = moves
        self._merge_id = merge_id

    def id(self) -> int:
        return self._merge_id

    def mergeWith(self, other: QUndoCommand) -> bool:
        if not isinstance(other, MoveMarkersCommand):
            return False
        if len(self.moves) != len(other.moves):
            return False
        if [m[0] for m in self.moves] != [m[0] for m in other.moves]:
            return False
        self.moves = [(m1[0], m1[1], m2[2]) for m1, m2 in zip(self.moves, other.moves)]
        return True

    def redo(self):
        for item, _, new_pos in self.moves:
            item.setPos(new_pos)

    def undo(self):
        for item, old_pos, _ in self.moves:
            item.setPos(old_pos)


class EditMarkersCommand(QUndoCommand):
    def __init__(self, window: "MainWindow", changes: list[tuple[MarkerItem, dict, dict]], merge_id: int = -1):
        super().__init__(window.tr("cmd.edit_markers"))
        self.window = window
        self.changes = changes
        self._merge_id = merge_id

    def id(self) -> int:
        return self._merge_id

    def mergeWith(self, other: QUndoCommand) -> bool:
        if not isinstance(other, EditMarkersCommand):
            return False
        if len(self.changes) != len(other.changes):
            return False
        if [c[0] for c in self.changes] != [c[0] for c in other.changes]:
            return False
        self.changes = [(c1[0], c1[1], c2[2]) for c1, c2 in zip(self.changes, other.changes)]
        return True

    def redo(self):
        for item, _, new_state in self.changes:
            item.apply_state(new_state)
            item.setVisible(self.window.is_layer_visible(item.layer_id))
        self.window.sync_ui_from_selection()
        self.window.refresh_layer_tree()

    def undo(self):
        for item, old_state, _ in self.changes:
            item.apply_state(old_state)
            item.setVisible(self.window.is_layer_visible(item.layer_id))
        self.window.sync_ui_from_selection()
        self.window.refresh_layer_tree()


class TransformBackgroundCommand(QUndoCommand):
    """Vratná změna podkladu (otočení, ořez, změna DPI, nahrazení) včetně přepočtu značek."""

    def __init__(
        self,
        window: "MainWindow",
        description: str,
        old_bg_state: dict,
        new_bg_state: dict,
        marker_changes: list[tuple[MarkerItem, dict, dict]],
        removed_markers: list[MarkerItem],
    ):
        super().__init__(description)
        self.window = window
        self.old_bg_state = old_bg_state
        self.new_bg_state = new_bg_state
        self.marker_changes = marker_changes
        self.removed_markers = removed_markers

    def redo(self):
        self.window.apply_background_state(self.new_bg_state)
        for item in self.removed_markers:
            item.setSelected(False)
            if item.scene() is not None:
                self.window.scene.removeItem(item)
        for item, _, new_s in self.marker_changes:
            item.apply_state(new_s)
        self.window.sync_ui_from_selection()
        self.window.refresh_layer_tree()

    def undo(self):
        self.window.apply_background_state(self.old_bg_state)
        for item in self.removed_markers:
            if item.scene() is None:
                self.window.scene.addItem(item)
            item.setVisible(self.window.is_layer_visible(item.layer_id))
        for item, old_s, _ in self.marker_changes:
            item.apply_state(old_s)
        self.window.sync_ui_from_selection()
        self.window.refresh_layer_tree()
