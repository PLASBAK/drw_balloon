"""
Build a lean, portable Windows single-EXE release of DRW Ballooning:

  release/DRW_Ballooning/
    ├── DRW_Ballooning.exe   (single self-contained exe with app_icon.ico & all libs/models)
    ├── settings.ini         (clean default settings, no personal paths)
    └── locales/
        ├── cs.json
        ├── en.json
        └── de.json

  release/DRW_Ballooning_<version>_win64.zip   (ready to upload to GitHub Releases)

Recommended usage (builds inside a clean minimal .venv-release so heavy dev
packages like PyTorch/CUDA/SciPy can NEVER bloat the executable):

    python build_release.py --clean-venv --version v1.1.0-beta.1

Or build using your current Python environment:

    pip install pyinstaller
    python build_release.py --version v1.1.0-beta.1
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile


DEFAULT_SETTINGS_INI = """[style]
diameter=36
border_color=#e51c23
fill_color=#ffffff
text_color=#000000
pad=2
auto_num=true

[ui]
language=en
theme=system
show_aware_cone=false
last_place_mode=place_aware
"""

# Minimal runtime dependencies (CPU-only, headless OpenCV to avoid GUI/FFmpeg bloat)
MINIMAL_BUILD_DEPS = [
    "PySide6>=6.6.0",
    "pypdfium2>=4.30.0",
    "Pillow>=10.0.0",
    "numpy>=1.24.0",
    "onnxruntime>=1.16.0",
    "opencv-python-headless>=4.8.0",
    "rapidocr-onnxruntime>=1.3.0",
    "pyinstaller>=6.0.0",
]


def _load_default_locales(repo_root: Path) -> dict[str, dict]:
    """Read DEFAULT_LOCALES from locales.py without requiring a running Qt app."""
    locales_src = (repo_root / "locales.py").read_text(encoding="utf-8")
    tree = ast.parse(locales_src)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "DEFAULT_LOCALES":
                    return ast.literal_eval(node.value)
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == "DEFAULT_LOCALES" and node.value is not None:
                return ast.literal_eval(node.value)
    raise RuntimeError("Could not find DEFAULT_LOCALES in locales.py")


def _ensure_clean_venv(repo_root: Path, recreate: bool = False) -> Path:
    """Create (or reuse) an isolated .venv-release with ONLY minimal runtime deps + PyInstaller."""
    venv_dir = repo_root / ".venv-release"
    py_bin = (
        venv_dir / "Scripts" / "python.exe"
        if sys.platform == "win32"
        else venv_dir / "bin" / "python"
    )
    if recreate and venv_dir.exists():
        print(f"Removing existing {venv_dir} ...")
        shutil.rmtree(venv_dir)

    if not py_bin.is_file():
        print(f"Creating clean release venv at {venv_dir} ...")
        subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)
        subprocess.run([str(py_bin), "-m", "pip", "install", "--upgrade", "pip"], check=True)
        subprocess.run(
            [str(py_bin), "-m", "pip", "install", *MINIMAL_BUILD_DEPS],
            check=True,
        )
        # Swap full opencv-python (pulled by rapidocr-onnxruntime) for smaller headless build
        subprocess.run(
            [str(py_bin), "-m", "pip", "uninstall", "-y", "opencv-python"],
            check=False,
        )
        subprocess.run(
            [str(py_bin), "-m", "pip", "install", "--force-reinstall", "--no-deps", "opencv-python-headless>=4.8.0"],
            check=True,
        )
    return py_bin


def build_release(
    version: str,
    skip_pyinstaller: bool = False,
    clean_venv: bool = False,
    recreate_venv: bool = False,
) -> Path:
    repo_root = Path(__file__).resolve().parent
    spec_path = repo_root / "DRW_Ballooning.spec"
    dist_exe = repo_root / "dist" / "DRW_Ballooning.exe"

    if not skip_pyinstaller:
        if not spec_path.is_file():
            raise FileNotFoundError(f"Missing {spec_path}")
        build_python = (
            _ensure_clean_venv(repo_root, recreate=recreate_venv)
            if (clean_venv or recreate_venv)
            else Path(sys.executable)
        )
        cmd = [str(build_python), "-m", "PyInstaller", "--clean", "--noconfirm", str(spec_path)]
        print("Running:", " ".join(cmd))
        subprocess.run(cmd, cwd=str(repo_root), check=True)

    if not dist_exe.is_file():
        raise FileNotFoundError(
            f"Expected single executable at {dist_exe}. Make sure PyInstaller finished cleanly."
        )

    release_root = repo_root / "release"
    bundle_dir = release_root / "DRW_Ballooning"
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy the single self-contained executable
    shutil.copy2(dist_exe, bundle_dir / "DRW_Ballooning.exe")

    # 2. Write clean default settings.ini (no personal recent_files)
    (bundle_dir / "settings.ini").write_text(DEFAULT_SETTINGS_INI, encoding="utf-8")

    # 3. Rebuild built-in locales/*.json fresh from DEFAULT_LOCALES in locales.py,
    #    then add any extra community translations (e.g. tr.json) from repo locales/
    locales_dir = bundle_dir / "locales"
    locales_dir.mkdir(parents=True, exist_ok=True)
    default_locales = _load_default_locales(repo_root)
    default_keys_low = {k.lower() for k in default_locales}
    builtin_locales: list[str] = []
    extra_locales: list[str] = []

    for lang_code, catalog in default_locales.items():
        out_json = locales_dir / f"{lang_code}.json"
        out_json.write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        builtin_locales.append(out_json.name)

    seen_extra: set[str] = set()
    for folder_name in ("locales", "locale"):
        repo_locales_dir = repo_root / folder_name
        if not repo_locales_dir.is_dir():
            continue
        for src_json in sorted(repo_locales_dir.glob("*.json")):
            stem_low = src_json.stem.lower()
            if stem_low in default_keys_low or stem_low in seen_extra:
                continue
            try:
                parsed = json.loads(src_json.read_text(encoding="utf-8"))
                if not isinstance(parsed, dict):
                    print(f"Warning: Skipping {src_json} (top-level JSON value is not an object).")
                    continue
            except Exception as exc:
                print(f"Warning: Skipping invalid locale JSON {src_json}: {exc}")
                continue
            dest_name = f"{stem_low}.json"
            shutil.copy2(src_json, locales_dir / dest_name)
            seen_extra.add(stem_low)
            extra_locales.append(dest_name)

    # 4. Pack release ZIP ready for GitHub Releases
    safe_ver = version.strip().replace(" ", "_")
    zip_name = f"DRW_Ballooning_{safe_ver}_win64.zip" if safe_ver else "DRW_Ballooning_win64.zip"
    zip_path = release_root / zip_name
    if zip_path.exists():
        zip_path.unlink()

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for file_path in sorted(bundle_dir.rglob("*")):
            if file_path.is_file():
                arcname = file_path.relative_to(release_root).as_posix()
                zf.write(file_path, arcname)

    exe_mb = dist_exe.stat().st_size / (1024 * 1024)
    zip_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"\nSingle EXE size       : {exe_mb:.1f} MB ({dist_exe})")
    print(f"Built-in locales      : {', '.join(sorted(builtin_locales))}")
    print(f"Extra repo locales    : {', '.join(sorted(extra_locales)) if extra_locales else '(none found in locales/)'}")
    print(f"Release bundle folder : {bundle_dir}")
    print(f"Release archive ready : {zip_path} ({zip_mb:.1f} MB)")
    return zip_path


def main():
    parser = argparse.ArgumentParser(description="Build DRW Ballooning single-exe portable release.")
    parser.add_argument(
        "--version",
        default="v1.1.0-beta.1",
        help="Version suffix for the output zip filename (e.g. v1.1.0-beta.1 or v1.1.0).",
    )
    parser.add_argument(
        "--clean-venv",
        action="store_true",
        help="Build inside a clean minimal .venv-release (prevents torch/CUDA/SciPy bloat).",
    )
    parser.add_argument(
        "--recreate-venv",
        action="store_true",
        help="Delete and recreate .venv-release from scratch before building.",
    )
    parser.add_argument(
        "--skip-pyinstaller",
        action="store_true",
        help="Reuse existing dist/DRW_Ballooning.exe and only regenerate locales, settings.ini, and zip.",
    )
    args = parser.parse_args()
    build_release(
        args.version,
        skip_pyinstaller=args.skip_pyinstaller,
        clean_venv=args.clean_venv,
        recreate_venv=args.recreate_venv,
    )


if __name__ == "__main__":
    main()
