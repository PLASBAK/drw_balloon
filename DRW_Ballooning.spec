# -*- mode: python ; coding: utf-8 -*-
"""
Lean PyInstaller single-file (--onefile) build specification for DRW Ballooning.

Packs ONLY the required runtime libraries (Python, PySide6 Core/Gui/Widgets,
pypdfium2, Pillow, NumPy, RapidOCR + its ONNX models, CPU onnxruntime,
gdt_classifier.onnx, and app_icon.ico) into a single portable DRW_Ballooning.exe
while aggressively excluding training/ML/CUDA/Qt bloat.

For the smallest possible EXE (~60-90 MB instead of 1+ GB), run:
    python build_release.py --clean-venv --version v1.1.0-beta.1
"""

from pathlib import Path
from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
)

ROOT = Path(SPECPATH).resolve()

datas = []
binaries = []
hiddenimports = [
    "onnxruntime.capi._pybind_state",
    "rapidocr_onnxruntime",
    "pyclipper",
    "shapely",
    "yaml",
    "cv2",
]

# 1. Custom GD&T symbol CNN model
gdt_model = ROOT / "gdt_classifier.onnx"
if gdt_model.is_file():
    datas.append((str(gdt_model), "."))

# 2. RapidOCR data files ONLY (config.yaml + bundled PP-OCR .onnx models)
#    Avoid collect_all() so optional GPU/training packages are never pulled in.
try:
    datas += collect_data_files("rapidocr_onnxruntime")
except Exception:
    pass

# 3. pypdfium2 + native pdfium.dll
for pkg in ("pypdfium2", "pypdfium2_raw"):
    try:
        datas += collect_data_files(pkg)
        binaries += collect_dynamic_libs(pkg)
    except Exception:
        pass

# 4. ONNX Runtime CPU native libs only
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
        # Heavy ML / training / scientific packages (e.g. from train_gdt_cnn.py env)
        "torch",
        "torchvision",
        "torchaudio",
        "triton",
        "tensorflow",
        "tensorboard",
        "keras",
        "jax",
        "scipy",
        "sklearn",
        "scikit-learn",
        "pandas",
        "matplotlib",
        "seaborn",
        "sympy",
        "numba",
        "llvmlite",
        "openvino",
        "paddle",
        "paddlepaddle",
        "transformers",
        "timm",
        "ultralytics",
        "cupy",
        # Dev / notebook / packaging tools
        "IPython",
        "jupyter",
        "notebook",
        "ipykernel",
        "pytest",
        "unittest",
        "pydoc",
        "doctest",
        "tkinter",
        "setuptools",
        "pkg_resources",
        "pip",
        "wheel",
        # Unused PySide6 modules (app only uses QtCore, QtGui, QtWidgets)
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtQml",
        "PySide6.QtQuick",
        "PySide6.QtQuick3D",
        "PySide6.QtQuickWidgets",
        "PySide6.QtMultimedia",
        "PySide6.QtMultimediaWidgets",
        "PySide6.Qt3DCore",
        "PySide6.Qt3DRender",
        "PySide6.Qt3DInput",
        "PySide6.Qt3DLogic",
        "PySide6.Qt3DAnimation",
        "PySide6.Qt3DExtras",
        "PySide6.QtCharts",
        "PySide6.QtDataVisualization",
        "PySide6.QtGraphs",
        "PySide6.QtSql",
        "PySide6.QtNetwork",
        "PySide6.QtNetworkAuth",
        "PySide6.QtPdf",
        "PySide6.QtPdfWidgets",
        "PySide6.QtPrintSupport",
        "PySide6.QtDesigner",
        "PySide6.QtHelp",
        "PySide6.QtTest",
        "PySide6.QtSensors",
        "PySide6.QtSerialPort",
        "PySide6.QtPositioning",
        "PySide6.QtBluetooth",
        "PySide6.QtNfc",
        "PySide6.QtRemoteObjects",
        "PySide6.QtScxml",
        "PySide6.QtStateMachine",
        "PySide6.QtWebSockets",
        "PySide6.QtWebChannel",
        "PySide6.QtSpatialAudio",
        "PySide6.QtTextToSpeech",
        "PySide6.QtHttpServer",
    ],
    noarchive=False,
    optimize=1,
)

# Strip unused Qt6 binaries/translations, OpenCV video codecs, and any CUDA/GPU/Torch DLLs
EXCLUDE_PREFIXES = (
    "PySide6/Qt6WebEngine",
    "PySide6/Qt6Quick",
    "PySide6/Qt6Qml",
    "PySide6/Qt6Multimedia",
    "PySide6/Qt63D",
    "PySide6/Qt6Charts",
    "PySide6/Qt6DataVisualization",
    "PySide6/Qt6Graphs",
    "PySide6/Qt6Sql",
    "PySide6/Qt6Network",
    "PySide6/Qt6Pdf",
    "PySide6/Qt6ShaderTools",
    "PySide6/Qt6VirtualKeyboard",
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
    "PySide6/Qt6SpatialAudio",
    "PySide6/Qt6TextToSpeech",
    "PySide6/opengl32sw.dll",
    "PySide6/translations",
    "PySide6/qml",
    "torch/",
    "scipy/",
    "matplotlib/",
    "pandas/",
)

EXCLUDE_SUBSTRINGS = (
    "opencv_videoio_ffmpeg",
    "onnxruntime_providers_cuda",
    "onnxruntime_providers_tensorrt",
    "onnxruntime_providers_dml",
    "onnxruntime_providers_openvino",
    "onnxruntime_providers_rocm",
    "cublas",
    "cudnn",
    "cudart",
    "cufft",
    "cusparse",
    "cusolver",
    "nvrtc",
    "nvinfer",
    "nvjitlink",
    "torch_cpu",
    "torch_cuda",
    "c10_cuda",
    "fbgemm",
)


def _should_keep(entry) -> bool:
    dest = entry[0].replace("\\", "/")
    low = dest.lower()
    if dest.startswith(EXCLUDE_PREFIXES):
        return False
    if any(tok in low for tok in EXCLUDE_SUBSTRINGS):
        return False
    return True


a.binaries = [b for b in a.binaries if _should_keep(b)]
a.datas = [d for d in a.datas if _should_keep(d)]

# Print top 15 largest bundled files during build so any unexpected bloat is obvious
_sized = []
for _dest, _src, _kind in list(a.binaries) + list(a.datas):
    try:
        _sz = Path(_src).stat().st_size
    except OSError:
        _sz = 0
    _sized.append((_sz, _dest))
_sized.sort(reverse=True)
_total_raw_mb = sum(s for s, _ in _sized) / (1024 * 1024)
print(f"\n[DRW_Ballooning.spec] Bundled binaries+datas raw total: {_total_raw_mb:.1f} MB")
print("[DRW_Ballooning.spec] Top 15 largest bundled files:")
for _sz, _dest in _sized[:15]:
    print(f"  {_sz / (1024 * 1024):6.2f} MB  {_dest}")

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
