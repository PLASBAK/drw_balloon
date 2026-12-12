import re
import sys
from pathlib import Path

from PySide6.QtCore import QSettings

ANGLES = [0, 45, 90, 135, 180, 225, 270, 315]
DIAMETER_PRESETS = [14, 16, 18, 20, 22, 24, 26, 28, 32, 36, 48, 60, 72, 96, 120, 150, 200, 250, 300, 400]
MAX_RECENT_FILES = 10
SUPPORTED_DROP_EXTS = {".pdf", ".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp", ".bproj"}


def get_app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def get_app_settings() -> QSettings:
    """Přenosné INI nastavení uložené přímo ve složce aplikace."""
    return QSettings(str(get_app_dir() / "settings.ini"), QSettings.Format.IniFormat)


def natural_sort_key(text: str):
    """Přirozené řazení textů značek (např. 1, 2, 10 místo 1, 10, 2)."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text)]


def step_diameter_preset(current: float, direction: int) -> int:
    """Vrátí nejbližší vyšší (direction > 0) nebo nižší (direction < 0) standardní průměr z řady."""
    if direction > 0:
        for val in DIAMETER_PRESETS:
            if val > current + 1e-6:
                return val
        return DIAMETER_PRESETS[-1]
    for val in reversed(DIAMETER_PRESETS):
        if val < current - 1e-6:
            return val
    return DIAMETER_PRESETS[0]