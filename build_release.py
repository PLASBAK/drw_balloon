"""
Build a portable Windows release of DRW Ballooning:

  release/DRW_Ballooning/
    ├── DRW_Ballooning.exe   (single self-contained exe with app_icon.ico & all libs/models)
    ├── settings.ini         (clean default settings, no personal paths)
    └── locales/
        ├── cs.json
        ├── en.json
        └── de.json

  release/DRW_Ballooning_<version>_win64.zip   (ready to upload to GitHub Releases)

Usage:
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


def build_release(version: str, skip_pyinstaller: bool = False) -> Path:
    repo_root = Path(__file__).resolve().parent
    spec_path = repo_root / "DRW_Ballooning.spec"
    dist_exe = repo_root / "dist" / "DRW_Ballooning.exe"

    if not skip_pyinstaller:
        if not spec_path.is_file():
            raise FileNotFoundError(f"Missing {spec_path}")
        cmd = [sys.executable, "-m", "PyInstaller", "--clean", "--noconfirm", str(spec_path)]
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

    # 3. Pre-create fresh locales/*.json from DEFAULT_LOCALES
    locales_dir = bundle_dir / "locales"
    locales_dir.mkdir(parents=True, exist_ok=True)
    default_locales = _load_default_locales(repo_root)
    for lang_code, catalog in default_locales.items():
        out_json = locales_dir / f"{lang_code}.json"
        out_json.write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")

    # 4. Pack release ZIP ready for GitHub Releases
    safe_ver = version.strip().replace(" ", "_")
    zip_name = f"DRW_Ballooning_{safe_ver}_win64.zip" if safe_ver else "DRW_Ballooning_win64.zip"
    zip_path = release_root / zip_name
    if zip_path.exists():
        zip_path.unlink()

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file_path in sorted(bundle_dir.rglob("*")):
            if file_path.is_file():
                arcname = file_path.relative_to(release_root).as_posix()
                zf.write(file_path, arcname)

    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"\nRelease bundle folder : {bundle_dir}")
    print(f"Release archive ready : {zip_path} ({size_mb:.1f} MB)")
    return zip_path


def main():
    parser = argparse.ArgumentParser(description="Build DRW Ballooning single-exe portable release.")
    parser.add_argument(
        "--version",
        default="v1.1.0-beta.1",
        help="Version suffix for the output zip filename (e.g. v1.1.0-beta.1 or v1.1.0).",
    )
    parser.add_argument(
        "--skip-pyinstaller",
        action="store_true",
        help="Reuse existing dist/DRW_Ballooning.exe and only regenerate locales, settings.ini, and zip.",
    )
    args = parser.parse_args()
    build_release(args.version, skip_pyinstaller=args.skip_pyinstaller)


if __name__ == "__main__":
    main()
