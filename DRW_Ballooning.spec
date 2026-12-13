# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller single-file (--onefile) build specification for DRW Ballooning.

Packs Python, PySide6, pypdfium2, Pillow, NumPy, RapidOCR (with its ONNX models
and config.yaml), onnxruntime, gdt_classifier.onnx, and app_icon.ico into a
single portable DRW_Ballooning.exe.

Build via:
    python build_release.py
or directly:
    pyinstaller --clean --noconfirm DRW_Ballooning.spec
"""

from pathlib import Path
from PyInstaller.utils.hooks import (
    collect_all,
    collect_data_files,
    collect_dynamic_libs,
)

ROOT = Path(SPECPATH).resolve()

datas = []
binaries = []
hiddenimports = [
    "onnxruntime.capi._pybind_state",
    "PIL._tkinter_finder",
]

# Bundle the custom GD&T symbol CNN model inside the single executable
gdt_model = ROOT / "gdt_classifier.onnx"
if gdt_model.is_file():
    datas.append((str(gdt_model), "."))

# Collect RapidOCR (bundled PP-OCR ONNX models, config.yaml, dictionaries, OpenCV deps)
for pkg in ("rapidocr_onnxruntime", "pypdfium2", "pypdfium2_raw"):
    try:
        pkg_datas, pkg_bins, pkg_hidden = collect_all(pkg)
        datas += pkg_datas
        binaries += pkg_bins
        hiddenimports += pkg_hidden
    except Exception:
        pass

# Collect ONNX Runtime native DLLs and metadata
try:
    binaries += collect_dynamic_libs("onnxruntime")
    datas += collect_data_files("onnxruntime")
except Exception:
    pass

a = Analysis(
    ["drw_balloon.py"],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter",
        "unittest",
        "pydoc",
        "pytest",
        "matplotlib",
        "scipy",
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtQml",
        "PySide6.QtQuick",
        "PySide6.QtMultimedia",
        "PySide6.Qt3DCore",
        "PySide6.QtCharts",
        "PySide6.QtSql",
        "PySide6.QtNetwork",
    ],
    noarchive=False,
    optimize=0,
)

# Strip unused Qt6 modules / software OpenGL to keep the single .exe lean
EXCLUDE_PREFIXES = (
    "PySide6/Qt6WebEngine",
    "PySide6/Qt6Quick",
    "PySide6/Qt6Qml",
    "PySide6/Qt6Multimedia",
    "PySide6/Qt63D",
    "PySide6/Qt6Charts",
    "PySide6/Qt6Sql",
    "PySide6/Qt6Network",
    "PySide6/Qt6Test",
    "PySide6/Qt6Designer",
    "PySide6/Qt6Help",
    "PySide6/Qt6Sensors",
    "PySide6/Qt6SerialPort",
    "PySide6/Qt6Positioning",
    "PySide6/Qt6Bluetooth",
    "PySide6/Qt6RemoteObjects",
    "PySide6/Qt6Scxml",
    "PySide6/Qt6StateMachine",
    "PySide6/Qt6WebSockets",
    "PySide6/Qt6WebChannel",
    "PySide6/opengl32sw.dll",
    "PySide6/translations",
    "PySide6/qml",
)

a.binaries = [
    b for b in a.binaries if not b[0].replace("\\", "/").startswith(EXCLUDE_PREFIXES)
]
a.datas = [
    d for d in a.datas if not d[0].replace("\\", "/").startswith(EXCLUDE_PREFIXES)
]

pyz = PYZ(a.pure)

icon_path = ROOT / "app_icon.ico"

# Single-file executable (all binaries & datas packed directly into EXE)
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="DRW_Ballooning",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,  # Keep UPX disabled to avoid onnxruntime/PySide6 DLL issues & AV false positives
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=[str(icon_path)] if icon_path.is_file() else None,
)
