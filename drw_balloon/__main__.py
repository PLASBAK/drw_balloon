from pathlib import Path
import sys

from PySide6.QtCore import QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication

from .config import get_app_dir, get_assets_dir
from .geometry import create_direction_icon
from .main_window import MainWindow


def register_bproj_association():
    """Zaregistruje příponu .bproj pro aktuálního uživatele (HKCU, bez admin práv)."""
    if sys.platform != "win32":
        return

    import ctypes
    import winreg

    ext = ".bproj"
    prog_id = "DRW_Ballooning.Project"
    description = "DRW Ballooning Project"

    if getattr(sys, "frozen", False):
        exe_path = str(Path(sys.executable).resolve())
        command = f'"{exe_path}" "%1"'
        icon_value = f'"{exe_path}",0'
    else:
        py_exe = str(Path(sys.executable).resolve())
        script_path = str(get_app_dir() / "drw_balloon.py")
        command = f'"{py_exe}" "{script_path}" "%1"'
        ico_path = get_assets_dir() / "app_icon.ico"
        if not ico_path.exists():
            ico_path = get_app_dir() / "app_icon.ico"
        icon_value = f'"{ico_path}",0' if ico_path.exists() else f'"{py_exe}",0'

    try:
        # Přeskočí zápis, pokud cesta v registrech už odpovídá aktuálnímu umístění .exe
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, rf"Software\Classes\{prog_id}\shell\open\command") as k:
                current_cmd, _ = winreg.QueryValueEx(k, "")
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, rf"Software\Classes\{ext}") as k:
                current_prog, _ = winreg.QueryValueEx(k, "")
            if current_cmd == command and current_prog == prog_id:
                return
        except OSError:
            pass

        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, rf"Software\Classes\{ext}") as k:
            winreg.SetValueEx(k, "", 0, winreg.REG_SZ, prog_id)

        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, rf"Software\Classes\{prog_id}") as k:
            winreg.SetValueEx(k, "", 0, winreg.REG_SZ, description)

        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, rf"Software\Classes\{prog_id}\DefaultIcon") as k:
            winreg.SetValueEx(k, "", 0, winreg.REG_SZ, icon_value)

        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, rf"Software\Classes\{prog_id}\shell\open\command") as k:
            winreg.SetValueEx(k, "", 0, winreg.REG_SZ, command)

        # Okamžitá aktualizace ikon a asociací ve Windows Exploreru
        ctypes.windll.shell32.SHChangeNotify(0x08000000, 0x0000, None, None)
    except Exception:
        pass


def main():
    register_bproj_association()
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setWindowIcon(create_direction_icon(135, QColor("#E51C23"), QColor("#FFFFFF")))
    window = MainWindow()
    window.show()

    if len(sys.argv) > 1:
        arg_path = Path(sys.argv[1])
        if arg_path.is_file():
            QTimer.singleShot(0, lambda p=str(arg_path.resolve()): window.handle_dropped_file(p))

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
