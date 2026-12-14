import os
import re
import sys
from pathlib import Path

from PySide6.QtCore import QSettings

APP_NAME = "DRW Ballooning"
APP_VERSION = "1.1.0-beta.3"
APP_REPO_URL = "https://github.com/zazagiki/drw_balloon"
APP_LICENSE = "GNU General Public License v3.0 (GPLv3)"

ANGLES = [0, 45, 90, 135, 180, 225, 270, 315]
DIAMETER_PRESETS = [14, 16, 18, 20, 22, 24, 26, 28, 32, 36, 48, 60, 72, 96, 120, 150, 200, 250, 300, 400]
MAX_RECENT_FILES = 10
SUPPORTED_DROP_EXTS = {".pdf", ".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp", ".bproj"}


def get_app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_assets_dir() -> Path:
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass) / "assets"
    return get_app_dir() / "assets"


def _is_dir_writable(path: Path) -> bool:
    try:
        probe = path / ".drw_write_test"
        probe.write_bytes(b"")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def get_app_settings() -> QSettings:
    """Přenosné INI nastavení ve složce aplikace, s fallbackem do %APPDATA% při read-only instalaci."""
    app_dir = get_app_dir()
    local_ini = app_dir / "settings.ini"
    if not getattr(sys, "frozen", False) or _is_dir_writable(app_dir):
        return QSettings(str(local_ini), QSettings.Format.IniFormat)

    appdata = os.environ.get("APPDATA")
    fallback_dir = (Path(appdata) / "DRW_Ballooning") if appdata else (Path.home() / ".drw_ballooning")
    fallback_dir.mkdir(parents=True, exist_ok=True)
    fallback_ini = fallback_dir / "settings.ini"
    if not fallback_ini.exists() and local_ini.is_file():
        try:
            fallback_ini.write_bytes(local_ini.read_bytes())
        except OSError:
            pass
    return QSettings(str(fallback_ini), QSettings.Format.IniFormat)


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