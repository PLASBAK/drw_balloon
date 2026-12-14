import argparse
import io
import json
import math
import os
from pathlib import Path
import random
import struct
import urllib.request

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

GDT_CLASSES: list[tuple[str, str, str]] = [
    ("straightness", "⏤", "Přímost"),
    ("flatness", "⏥", "Rovinnost"),
    ("circularity", "○", "Kruhovitost"),
    ("cylindricity", "⌭", "Válcovitost"),
    ("profile_line", "⌒", "Profil čáry"),
    ("profile_surface", "⌓", "Profil plochy"),
    ("parallelism", "∥", "Rovnoběžnost"),
    ("perpendicularity", "⊥", "Kolmost"),
    ("angularity", "∠", "Sklon"),
    ("position", "⌖", "Poloha"),
    ("concentricity", "◎", "Souosost"),
    ("symmetry", "⌯", "Souměrnost"),
    ("circular_runout", "↗", "Jednoduché házení"),
    ("total_runout", "⌰", "Celkové házení"),
    ("non_gdt", "", "Jiný symbol"),
]

GDT_SHORT_CODES: dict[str, str] = {
    "straightness": "STR",
    "flatness": "FLAT",
    "circularity": "CIRC",
    "cylindricity": "CYL",
    "profile_line": "PROFL",
    "profile_surface": "PROFS",
    "parallelism": "PAR",
    "perpendicularity": "PERP",
    "angularity": "ANG",
    "position": "POS",
    "concentricity": "CONC",
    "symmetry": "SYM",
    "circular_runout": "RUN",
    "total_runout": "TRUN",
    "non_gdt": "NON",
}

GDT_CLASS_TO_INDEX: dict[str, int] = {name: i for i, (name, _, _) in enumerate(GDT_CLASSES)}
NON_GDT_INDEX: int = GDT_CLASS_TO_INDEX["non_gdt"]
DEFAULT_FONT_MAP_NAME: str = "gdt_font_map.json"

# Úrovně degradace pro trénování (curriculum) i stratifikovanou validaci:
# - clean: ostré vektorové exporty
# - medium: běžné rastrové PNG/TIFF exporty (150–200 DPI, lehká komprese)
# - hard: silnější poškození (tenké pero, výpadky toneru, okraje rámečku, šum)
# - extreme_combo: kombinace více vad současně (šrafování + JPEG + eroze + zkosení + prahování)
SEVERITY_PROFILES: dict[str, dict[str, float]] = {
    "clean": {
        "shift_px": 2.5,
        "border_prob": 0.15,
        "cross_line_prob": 0.0,
        "dropout_prob": 0.0,
        "rot_deg": 1.5,
        "shear": 0.0,
        "morph_prob": 0.0,
        "low_dpi_prob": 0.0,
        "blur_prob": 0.15,
        "jpeg_prob": 0.0,
        "thresh_prob": 0.0,
        "noise_prob": 0.15,
    },
    "medium": {
        "shift_px": 4.5,
        "border_prob": 0.45,
        "cross_line_prob": 0.12,
        "dropout_prob": 0.15,
        "rot_deg": 4.0,
        "shear": 0.04,
        "morph_prob": 0.25,
        "low_dpi_prob": 0.40,
        "blur_prob": 0.35,
        "jpeg_prob": 0.30,
        "thresh_prob": 0.05,
        "noise_prob": 0.45,
    },
    "hard": {
        "shift_px": 6.5,
        "border_prob": 0.65,
        "cross_line_prob": 0.32,
        "dropout_prob": 0.40,
        "rot_deg": 6.5,
        "shear": 0.08,
        "morph_prob": 0.55,
        "low_dpi_prob": 0.65,
        "blur_prob": 0.50,
        "jpeg_prob": 0.50,
        "thresh_prob": 0.25,
        "noise_prob": 0.65,
    },
    "extreme_combo": {
        "shift_px": 8.0,
        "border_prob": 0.80,
        "cross_line_prob": 0.50,
        "dropout_prob": 0.60,
        "rot_deg": 8.5,
        "shear": 0.11,
        "morph_prob": 0.75,
        "low_dpi_prob": 0.85,
        "blur_prob": 0.60,
        "jpeg_prob": 0.75,
        "thresh_prob": 0.45,
        "noise_prob": 0.80,
    },
}

MIXED_PHASE2_WEIGHTS: dict[str, float] = {
    "clean": 0.15,
    "medium": 0.35,
    "hard": 0.30,
    "extreme_combo": 0.20,
}

_CAD_FONT_CHAR_MAP: dict[str, str] = {
    "straightness": "a",
    "flatness": "g",
    "circularity": "u",
    "cylindricity": "e",
    "profile_line": "c",
    "profile_surface": "k",
    "parallelism": "f",
    "perpendicularity": "b",
    "angularity": "d",
    "position": "j",
    "concentricity": "r",
    "symmetry": "i",
    "circular_runout": "h",
    "total_runout": "t",
}

_OPEN_FONT_URLS: dict[str, str] = {
    "DejaVuSans.ttf": "https://raw.githubusercontent.com/dejavu-fonts/dejavu-fonts/master/ttf/DejaVuSans.ttf",
    "NotoSansSymbols2-Regular.ttf": "https://raw.githubusercontent.com/notofonts/symbols/main/fonts/NotoSansSymbols2/full/ttf/NotoSansSymbols2-Regular.ttf",
}

_SYSTEM_FONT_CANDIDATES = {
    "seguisym.ttf",
    "cambria.ttc",
    "arialuni.ttf",
    "dejavusans.ttf",
    "notosanssymbols2-regular.ttf",
    "isocpeur.ttf",
    "isocp___.ttf",
    "segoeui.ttf",
    "arial.ttf",
}

_CAD_GDT_FONT_CANDIDATES = {
    "amgdt___.ttf",
    "amgdt.ttf",
    "gdt_____.ttf",
    "gdt.ttf",
    "swgdt.ttf",
}


def download_open_fonts(fonts_dir: Path):
    """Stáhne otevřené TTF fonty s kompletní sadou ISO 1101 znaků do lokální složky fonts/."""
    fonts_dir.mkdir(parents=True, exist_ok=True)
    for fname, url in _OPEN_FONT_URLS.items():
        dest = fonts_dir / fname
        if dest.is_file() and dest.stat().st_size > 10_000:
            continue
        try:
            print(f"Stahuji otevřený font {fname}...")
            urllib.request.urlretrieve(url, str(dest))
        except Exception as exc:
            print(f"  Přeskočeno ({fname}): {exc}")


def get_default_font_map_path() -> Path:
    return Path(__file__).resolve().parent / DEFAULT_FONT_MAP_NAME


def load_font_map(font_map_path: Path | None = None) -> dict | None:
    """Načte JSON tabulku mapování fontů (gdt_font_map.json), pokud existuje."""
    target = Path(font_map_path) if font_map_path is not None else get_default_font_map_path()
    if not target.is_file():
        return None
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"Varování: Nepodařilo se načíst mapu fontů '{target}': {exc}")
        return None
    if not isinstance(raw, dict) or not isinstance(raw.get("fonts"), dict):
        print(f"Varování: Neplatný formát souboru '{target}' (chybí slovník 'fonts').")
        return None

    normalized_fonts: dict[str, dict] = {}
    for k, v in raw["fonts"].items():
        if isinstance(k, str) and isinstance(v, dict):
            normalized_fonts[k.lower()] = v
    return {
        "version": int(raw.get("version", 1)),
        "path": str(target),
        "fonts": normalized_fonts,
    }


def get_expected_mappings_for_font(source_kind: str) -> dict[str, str]:
    """Vrátí výchozí očekávané mapování znak -> název GD&T třídy podle typu fontu."""
    if source_kind == "cad":
        return {ch: cname for cname, ch in _CAD_FONT_CHAR_MAP.items() if ch}
    return {sym: cname for cname, sym, _ in GDT_CLASSES[:-1] if sym}


def discover_font_files(
    allow_download: bool = True,
    extra_font_paths: list[Path] | None = None,
    extra_filenames: set[str] | None = None,
) -> list[tuple[Path, str]]:
    """
    Vyhledá lokální, systémové a CAD fonty ve stejném pořadí jako trénování.
    Vrací seznam dvojic (Path, source_kind), kde source_kind je 'unicode', 'cad' nebo 'custom'.
    """
    root_dir = Path(__file__).resolve().parent
    local_fonts_dir = root_dir / "fonts"
    if allow_download:
        download_open_fonts(local_fonts_dir)

    search_dirs: list[Path] = [local_fonts_dir]
    win_dir = os.environ.get("WINDIR")
    if win_dir:
        search_dirs.append(Path(win_dir) / "Fonts")
    search_dirs.extend([Path("/usr/share/fonts"), Path("/System/Library/Fonts")])

    extra_names_low = {n.lower() for n in (extra_filenames or set())}
    found_sys: list[tuple[Path, str]] = []
    found_cad: list[tuple[Path, str]] = []
    found_custom: list[tuple[Path, str]] = []
    seen: set[str] = set()

    def _register(p: Path, forced_kind: str | None = None):
        if not p.is_file():
            return
        full_key = str(p.resolve()).lower()
        if full_key in seen:
            return
        low_name = p.name.lower()
        if forced_kind == "custom":
            seen.add(full_key)
            if low_name in _CAD_GDT_FONT_CANDIDATES:
                found_cad.append((p, "cad"))
            elif low_name in _SYSTEM_FONT_CANDIDATES:
                found_sys.append((p, "unicode"))
            else:
                found_custom.append((p, "custom"))
            return
        if low_name in _SYSTEM_FONT_CANDIDATES:
            seen.add(full_key)
            found_sys.append((p, "unicode"))
        elif low_name in _CAD_GDT_FONT_CANDIDATES:
            seen.add(full_key)
            found_cad.append((p, "cad"))
        elif low_name in extra_names_low:
            seen.add(full_key)
            found_custom.append((p, "custom"))

    for base in search_dirs:
        if not base.is_dir():
            continue
        for p in base.rglob("*"):
            if p.is_file():
                _register(p)

    for prog_env in ("ProgramFiles", "ProgramFiles(x86)"):
        pf = os.environ.get(prog_env)
        if not pf:
            continue
        for vendor in ("Autodesk", "SOLIDWORKS Corp"):
            vdir = Path(pf) / vendor
            if not vdir.is_dir():
                continue
            for p in vdir.rglob("*.ttf"):
                _register(p)

    for extra_p in extra_font_paths or []:
        if extra_p and Path(extra_p).is_file():
            _register(Path(extra_p), forced_kind="custom")

    return found_sys + found_cad + found_custom


def _discover_font_glyphs(
    allow_download: bool = True,
    font_map_path: Path | None = None,
) -> dict[int, list[tuple[ImageFont.FreeTypeFont, str]]]:
    """
    Stáhne open-source fonty, prohledá Windows i CAD složky a ověří vykreslitelné GD&T znaky.
    Pokud existuje tabulka gdt_font_map.json (nebo --font-map), použije pro mapované fonty
    přesně ověřená přiřazení (včetně přeskočených fontů a negativních znaků non_gdt).
    """
    font_map = load_font_map(font_map_path)
    fonts_table: dict[str, dict] = font_map["fonts"] if font_map else {}

    extra_paths: list[Path] = []
    for entry in fonts_table.values():
        hint = entry.get("font_path")
        if isinstance(hint, str) and hint:
            hp = Path(hint)
            if hp.is_file():
                extra_paths.append(hp)

    discovered = discover_font_files(
        allow_download=allow_download,
        extra_font_paths=extra_paths,
        extra_filenames=set(fonts_table.keys()),
    )

    def _render_test_char(fnt: ImageFont.FreeTypeFont, ch: str) -> np.ndarray:
        im = Image.new("L", (96, 96), 0)
        d = ImageDraw.Draw(im)
        d.text((48, 48), ch, fill=255, font=fnt, anchor="mm")
        return np.asarray(im, dtype=np.uint8)

    glyphs_by_class: dict[int, list[tuple[ImageFont.FreeTypeFont, str]]] = {
        i: [] for i in range(len(GDT_CLASSES))
    }
    sizes = [46, 54, 64]

    mapped_names: list[str] = []
    skipped_names: list[str] = []
    fallback_names: list[str] = []

    for fpath, source_kind in discovered:
        font_key = fpath.name.lower()
        map_entry = fonts_table.get(font_key)

        if map_entry is not None:
            if not map_entry.get("enabled", True):
                skipped_names.append(fpath.name)
                continue
            raw_mappings = map_entry.get("mappings", [])
            char_class_pairs: list[tuple[str, int]] = []
            if isinstance(raw_mappings, list):
                for item in raw_mappings:
                    if not isinstance(item, dict):
                        continue
                    ch = item.get("char")
                    cname = item.get("class")
                    if isinstance(ch, str) and len(ch) == 1 and cname in GDT_CLASS_TO_INDEX:
                        char_class_pairs.append((ch, GDT_CLASS_TO_INDEX[cname]))
            mapped_names.append(fpath.name)
            for sz in sizes:
                try:
                    fnt = ImageFont.truetype(str(fpath), sz)
                    notdef_ref = _render_test_char(fnt, "\uffff")
                except Exception:
                    continue
                for ch, cls_idx in char_class_pairs:
                    try:
                        arr = _render_test_char(fnt, ch)
                        if arr.max() > 40 and not np.array_equal(arr, notdef_ref):
                            glyphs_by_class[cls_idx].append((fnt, ch))
                    except Exception:
                        pass
            continue

        # Fallback pro fonty, které zatím nejsou v gdt_font_map.json
        fallback_names.append(fpath.name)
        expected = get_expected_mappings_for_font(source_kind)
        for sz in sizes:
            try:
                fnt = ImageFont.truetype(str(fpath), sz)
                notdef_ref = _render_test_char(fnt, "\uffff")
            except Exception:
                continue
            for ch, cname in expected.items():
                cls_idx = GDT_CLASS_TO_INDEX.get(cname)
                if cls_idx is None:
                    continue
                try:
                    arr = _render_test_char(fnt, ch)
                    if arr.max() > 40 and not np.array_equal(arr, notdef_ref):
                        glyphs_by_class[cls_idx].append((fnt, ch))
                except Exception:
                    pass

    if font_map:
        print(f"Mapa fontů načtena: {font_map['path']}")
        print(
            f"  Ověřené mapované fonty ({len(mapped_names)}): {mapped_names}"
            + (f" | Přeskočené ({len(skipped_names)}): {skipped_names}" if skipped_names else "")
            + (f" | Výchozí fallback ({len(fallback_names)}): {fallback_names}" if fallback_names else "")
        )
        if glyphs_by_class[NON_GDT_INDEX]:
            print(f"  Negativní fontové glyfy (non_gdt): {len(glyphs_by_class[NON_GDT_INDEX])} variant")
    else:
        print(f"Použité fonty ({len(fallback_names)}): {fallback_names}")
    return glyphs_by_class


def _draw_arrow(
    draw: ImageDraw.ImageDraw,
    tip: tuple[float, float],
    angle_rad: float,
    length: float,
    width: float,
    th: int,
    filled: bool = True,
):
    tx, ty = tip
    bx = tx - length * math.cos(angle_rad)
    by = ty - length * math.sin(angle_rad)
    nx = -math.sin(angle_rad) * (width * 0.5)
    ny = math.cos(angle_rad) * (width * 0.5)
    p1 = (bx + nx, by + ny)
    p2 = (bx - nx, by - ny)
    if filled:
        draw.polygon([(tx, ty), p1, p2], fill=255)
    else:
        draw.line([p1, (tx, ty), p2], fill=255, width=th)


def _draw_parametric_symbol(
    draw: ImageDraw.ImageDraw,
    name: str,
    cx: float,
    cy: float,
    sc: float,
    th: int,
    rng: random.Random,
):
    """Vykreslí parametrický ISO 1101 / ASME Y14.5 symbol na plátně 96×96 px."""
    if name == "straightness":
        hw = rng.uniform(25.0, 35.0) * sc
        draw.line([(cx - hw, cy), (cx + hw, cy)], fill=255, width=th)

    elif name == "flatness":
        w = rng.uniform(22.0, 30.0) * sc
        h = rng.uniform(13.0, 19.5) * sc
        skew = rng.uniform(7.5, 14.0) * sc
        pts = [
            (cx - w + skew, cy - h),
            (cx + w + skew, cy - h),
            (cx + w - skew, cy + h),
            (cx - w - skew, cy + h),
        ]
        draw.polygon(pts, outline=255, width=th)

    elif name == "circularity":
        r = rng.uniform(21.5, 29.5) * sc
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=255, width=th)

    elif name == "cylindricity":
        r = rng.uniform(14.0, 20.0) * sc
        L = rng.uniform(26.0, 33.0) * sc
        ang = math.radians(rng.uniform(55.0, 68.0))
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=255, width=th)
        dx = L * math.cos(ang)
        dy = L * math.sin(ang)
        off_x = (r + rng.uniform(3.0, 6.5) * sc) / math.sin(ang)
        draw.line([(cx - off_x - dx, cy + dy), (cx - off_x + dx, cy - dy)], fill=255, width=th)
        draw.line([(cx + off_x - dx, cy + dy), (cx + off_x + dx, cy - dy)], fill=255, width=th)

    elif name == "profile_line":
        r = rng.uniform(22.5, 30.0) * sc
        cy_a = cy + rng.uniform(9.5, 14.0) * sc
        draw.arc([cx - r, cy_a - r, cx + r, cy_a + r], start=180, end=360, fill=255, width=th)

    elif name == "profile_surface":
        r = rng.uniform(22.5, 30.0) * sc
        cy_a = cy + rng.uniform(9.5, 14.0) * sc
        draw.arc([cx - r, cy_a - r, cx + r, cy_a + r], start=180, end=360, fill=255, width=th)
        draw.line([(cx - r, cy_a), (cx + r, cy_a)], fill=255, width=th)

    elif name == "parallelism":
        ang = math.radians(rng.uniform(55.0, 72.0))
        L = rng.uniform(25.5, 31.5) * sc
        sep = rng.uniform(8.0, 13.5) * sc
        dx = L * math.cos(ang)
        dy = L * math.sin(ang)
        for sgn in (-1.0, 1.0):
            ox = sgn * sep
            draw.line([(cx + ox - dx, cy + dy), (cx + ox + dx, cy - dy)], fill=255, width=th)

    elif name == "perpendicularity":
        w = rng.uniform(22.5, 30.0) * sc
        h = rng.uniform(22.5, 29.0) * sc
        draw.line([(cx - w, cy + h), (cx + w, cy + h)], fill=255, width=th)
        draw.line([(cx, cy + h), (cx, cy - h)], fill=255, width=th)

    elif name == "angularity":
        w = rng.uniform(22.5, 30.0) * sc
        h = rng.uniform(19.5, 26.0) * sc
        top_x = cx + w * rng.uniform(0.55, 0.95)
        draw.line([(cx - w, cy + h), (cx + w, cy + h)], fill=255, width=th)
        draw.line([(cx - w, cy + h), (top_x, cy - h)], fill=255, width=th)

    elif name == "position":
        r = rng.uniform(15.5, 21.5) * sc
        arm = rng.uniform(26.0, 33.0) * sc
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=255, width=th)
        draw.line([(cx - arm, cy), (cx + arm, cy)], fill=255, width=th)
        draw.line([(cx, cy - arm), (cx, cy + arm)], fill=255, width=th)

    elif name == "concentricity":
        r_out = rng.uniform(22.5, 29.5) * sc
        r_in = r_out * rng.uniform(0.36, 0.58)
        draw.ellipse([cx - r_out, cy - r_out, cx + r_out, cy + r_out], outline=255, width=th)
        draw.ellipse([cx - r_in, cy - r_in, cx + r_in, cy + r_in], outline=255, width=th)

    elif name == "symmetry":
        w_mid = rng.uniform(26.0, 33.0) * sc
        w_out = w_mid * rng.uniform(0.52, 0.72)
        gap = rng.uniform(9.0, 13.5) * sc
        draw.line([(cx - w_mid, cy), (cx + w_mid, cy)], fill=255, width=th)
        draw.line([(cx - w_out, cy - gap), (cx + w_out, cy - gap)], fill=255, width=th)
        draw.line([(cx - w_out, cy + gap), (cx + w_out, cy + gap)], fill=255, width=th)

    elif name == "circular_runout":
        ang = math.radians(rng.uniform(44.0, 66.0))
        L = rng.uniform(25.5, 31.5) * sc
        dx = L * math.cos(ang)
        dy = L * math.sin(ang)
        p0 = (cx - dx, cy + dy)
        p1 = (cx + dx, cy - dy)
        draw.line([p0, p1], fill=255, width=th)
        _draw_arrow(
            draw,
            p1,
            -ang,
            rng.uniform(12.5, 17.5) * sc,
            rng.uniform(7.5, 10.8) * sc,
            th,
            filled=rng.random() < 0.75,
        )

    elif name == "total_runout":
        ang = math.radians(rng.uniform(46.0, 66.0))
        L = rng.uniform(23.0, 28.5) * sc
        sep = rng.uniform(9.0, 13.0) * sc
        dx = L * math.cos(ang)
        dy = L * math.sin(ang)
        tips = []
        filled = rng.random() < 0.75
        for sgn in (-1.0, 1.0):
            ox = sgn * sep
            p0 = (cx + ox - dx, cy + dy)
            p1 = (cx + ox + dx, cy - dy)
            draw.line([p0, p1], fill=255, width=th)
            _draw_arrow(draw, p1, -ang, rng.uniform(12.0, 15.8) * sc, rng.uniform(7.2, 9.8) * sc, th, filled=filled)
            tips.append(p0)
        draw.line([tips[0], tips[1]], fill=255, width=th)

    else:  # non_gdt: šrafování, prázdná buňka, rámečky, písmena/čísla, náhodné tahy
        mode = rng.randint(0, 5)
        if mode == 0:
            pass
        elif mode == 1:
            for k in range(-4, 5):
                off = k * rng.randint(12, 20)
                draw.line([(0, off), (96, 96 + off)], fill=255, width=rng.choice([2, 3]))
        elif mode == 2:
            draw.rectangle([18, 18, 78, 78], outline=255, width=th)
        elif mode == 3:
            draw.line([(24, 20), (24, 76), (70, 76)], fill=255, width=th)
        elif mode == 4:
            ch = rng.choice(list("O0ABMPR8"))
            draw.text((cx, cy), ch, fill=255, anchor="mm")
        else:
            for _ in range(rng.randint(1, 3)):
                draw.line(
                    [(rng.randint(8, 88), rng.randint(8, 88)), (rng.randint(8, 88), rng.randint(8, 88))],
                    fill=255,
                    width=th,
                )


def _apply_profile_degradations(
    pil: Image.Image,
    draw: ImageDraw.ImageDraw,
    canvas_size: int,
    profile_name: str,
    rng: random.Random,
) -> np.ndarray:
    """Aplikuje řízenou kombinaci vad podle zvoleného profilu obtížnosti."""
    cfg = SEVERITY_PROFILES[profile_name]
    S = canvas_size

    # 1. Okrajové linky rámečku buňky zasahující do výřezu
    if rng.random() < cfg["border_prob"]:
        b_th = rng.choice([2, 3, 4])
        if rng.random() < 0.55:
            y_b = rng.randint(0, 5)
            draw.line([(0, y_b), (S - 1, y_b)], fill=255, width=b_th)
        if rng.random() < 0.55:
            y_b = S - 1 - rng.randint(0, 5)
            draw.line([(0, y_b), (S - 1, y_b)], fill=255, width=b_th)
        if rng.random() < 0.55:
            x_b = rng.randint(0, 5)
            draw.line([(x_b, 0), (x_b, S - 1)], fill=255, width=b_th)
        if rng.random() < 0.55:
            x_b = S - 1 - rng.randint(0, 5)
            draw.line([(x_b, 0), (x_b, S - 1)], fill=255, width=b_th)

    # 2. Cizí čáry procházející buňkou (šrafování, osová čára nebo pomocná čára kóty)
    if rng.random() < cfg["cross_line_prob"]:
        num_lines = 2 if (profile_name == "extreme_combo" and rng.random() < 0.35) else 1
        for _ in range(num_lines):
            line_val = rng.randint(110, 220)
            if rng.random() < 0.65:
                offset = rng.randint(-S // 2, S // 2)
                if rng.random() < 0.5:
                    draw.line([(offset, 0), (S + offset, S)], fill=line_val, width=2)
                else:
                    draw.line([(offset, S), (S + offset, 0)], fill=line_val, width=2)
            else:
                pos = rng.choice([rng.randint(6, 18), rng.randint(S - 18, S - 6)])
                if rng.random() < 0.5:
                    draw.line([(0, pos), (S, pos)], fill=line_val, width=2)
                else:
                    draw.line([(pos, 0), (pos, S)], fill=line_val, width=2)

    # 3. Výpadky toneru / přerušené tahy (1–4 drobné mezery uvnitř znaku)
    if rng.random() < cfg["dropout_prob"]:
        max_gaps = 4 if profile_name == "extreme_combo" else 2
        for _ in range(rng.randint(1, max_gaps)):
            gx = rng.randint(16, S - 16)
            gy = rng.randint(16, S - 16)
            gw = rng.randint(2, 5)
            gh = rng.randint(2, 5)
            draw.rectangle([gx, gy, gx + gw, gy + gh], fill=0)

    # 4. Pootočení a afinní zkosení (shear)
    max_rot = cfg["rot_deg"]
    if max_rot > 0.0 and rng.random() < 0.75:
        pil = pil.rotate(rng.uniform(-max_rot, max_rot), resample=Image.Resampling.BILINEAR, fillcolor=0)
    max_sh = cfg["shear"]
    if max_sh > 0.0 and rng.random() < 0.45:
        sh_x = rng.uniform(-max_sh, max_sh)
        sh_y = rng.uniform(-max_sh, max_sh)
        half = S * 0.5
        pil = pil.transform(
            (S, S),
            Image.Transform.AFFINE,
            (1, sh_x, -sh_x * half, sh_y, 1, -sh_y * half),
            fillcolor=0,
        )

    # 5. Morfologie: zesílení (rozpitý toner) nebo zeslabení (tenké CAD pero)
    if rng.random() < cfg["morph_prob"]:
        if rng.random() < 0.5:
            pil = pil.filter(ImageFilter.MaxFilter(3))
        else:
            pil = pil.filter(ImageFilter.MinFilter(3))

    # 6. Simulace nízkého DPI skenu / PDF rasterizace
    if rng.random() < cfg["low_dpi_prob"]:
        min_sz = 16 if profile_name == "extreme_combo" else 22
        mid_sz = rng.randint(min_sz, 42)
        resamp = Image.Resampling.NEAREST if rng.random() < 0.25 else Image.Resampling.BILINEAR
        pil = pil.resize((mid_sz, mid_sz), resample=resamp)

    if rng.random() < cfg["blur_prob"]:
        pil = pil.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.95)))

    pil_32 = pil.resize((32, 32), resample=Image.Resampling.BILINEAR)

    # 7. Ztrátová JPEG komprese v paměti
    if rng.random() < cfg["jpeg_prob"]:
        q_low = 30 if profile_name == "extreme_combo" else 55
        buf = io.BytesIO()
        pil_32.save(buf, format="JPEG", quality=rng.randint(q_low, 82))
        buf.seek(0)
        pil_32 = Image.open(buf).convert("L")

    small = np.asarray(pil_32, dtype=np.float32) / 255.0

    # 8. Náhodné binární prahování nebo aditivní Gaussův šum
    if rng.random() < cfg["thresh_prob"]:
        thr = rng.uniform(0.32, 0.58)
        small = (small >= thr).astype(np.float32)
    elif rng.random() < cfg["noise_prob"]:
        sigma = 0.055 if profile_name == "extreme_combo" else 0.03
        noise = np.random.normal(0.0, rng.uniform(0.008, sigma), small.shape).astype(np.float32)
        small = np.clip(small + noise, 0.0, 1.0)

    return np.clip(small * rng.uniform(0.75, 1.15), 0.0, 1.0)


def render_gdt_symbol_sample(
    class_idx: int,
    rng: random.Random,
    font_glyphs: dict[int, list[tuple[ImageFont.FreeTypeFont, str]]],
    profile_name: str = "medium",
) -> np.ndarray:
    S = 96
    pil = Image.new("L", (S, S), 0)
    draw = ImageDraw.Draw(pil)

    max_shift = SEVERITY_PROFILES[profile_name]["shift_px"]
    cx = S * 0.5 + rng.uniform(-max_shift, max_shift)
    cy = S * 0.5 + rng.uniform(-max_shift, max_shift)
    sc = rng.uniform(0.70, 1.08)
    th = rng.choice([3, 3, 4, 4, 5, 6])

    candidates = font_glyphs.get(class_idx, [])
    font_prob = 0.35 if class_idx == NON_GDT_INDEX else 0.50
    if candidates and rng.random() < font_prob:
        fnt, ch = rng.choice(candidates)
        draw.text((cx, cy), ch, fill=255, font=fnt, anchor="mm")
    else:
        _draw_parametric_symbol(draw, GDT_CLASSES[class_idx][0], cx, cy, sc, th, rng)

    return _apply_profile_degradations(pil, draw, S, profile_name, rng)


# ---------------------------------------------------------------------------
# Sample sheet visualization (no PyTorch required)
# ---------------------------------------------------------------------------

def _load_ui_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        Path(os.environ.get("WINDIR", "")) / "Fonts" / "segoeui.ttf",
        Path(os.environ.get("WINDIR", "")) / "Fonts" / "arial.ttf",
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
    ]
    for p in candidates:
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size)
            except Exception:
                pass
    return ImageFont.load_default()


def generate_sample_sheet(
    set_name: str,
    out_path: Path,
    font_glyphs: dict[int, list[tuple[ImageFont.FreeTypeFont, str]]],
    rows: int = 20,
    cols: int = 25,
    scale: int = 2,
    seed: int = 42,
    order: str = "by-class",
    paper_style: bool = False,
) -> Path:
    """
    Vygeneruje přehledový kontaktní list (výchozí 20 × 25 = 500 vzorků)
    pro vizuální kontrolu syntetických trénovacích dat bez spouštění trénování.
    """
    rng = random.Random(seed)
    np.random.seed(seed)

    total = rows * cols
    num_classes = len(GDT_CLASSES)

    # Rovnoměrné rozdělení všech 15 tříd napříč 20 × 25 = 500 dlaždicemi
    base_per_class, rem = divmod(total, num_classes)
    class_plan: list[int] = []
    for c_idx in range(num_classes):
        cnt = base_per_class + (1 if c_idx < rem else 0)
        class_plan.extend([c_idx] * cnt)
    if order == "random":
        rng.shuffle(class_plan)

    tile_px = max(32, int(32 * scale))
    label_h = 14
    cell_w = tile_px
    cell_h = tile_px + label_h
    gap = 4
    pad = 12
    header_h = 40

    img_w = pad * 2 + cols * cell_w + (cols - 1) * gap
    img_h = header_h + pad + rows * cell_h + (rows - 1) * gap + pad

    bg_color = (242, 244, 247) if paper_style else (24, 26, 30)
    hdr_color = (25, 29, 36) if paper_style else (238, 240, 244)
    sub_color = (90, 98, 110) if paper_style else (150, 158, 170)
    cap_bg = (226, 230, 236) if paper_style else (38, 41, 48)
    cap_fg = (35, 42, 54) if paper_style else (204, 210, 220)
    border_col = (195, 202, 212) if paper_style else (64, 69, 79)

    sheet = Image.new("RGB", (img_w, img_h), bg_color)
    draw = ImageDraw.Draw(sheet)

    title_font = _load_ui_font(16)
    sub_font = _load_ui_font(12)
    cap_font = _load_ui_font(10)

    mode_str = "paper view (black ink on white)" if paper_style else "raw 32x32 CNN input (white ink on black)"
    title_text = f"GD&T Synthetic Samples — [{set_name}]  ({rows} x {cols} = {total} tiles)"
    sub_text = f"order: {order}  |  tile: 32x32 @ {scale}x nearest  |  {mode_str}"
    draw.text((pad, 8), title_text, fill=hdr_color, font=title_font)
    draw.text((pad, 27), sub_text, fill=sub_color, font=sub_font)

    mixed_profiles = list(MIXED_PHASE2_WEIGHTS.keys())
    mixed_weights = [MIXED_PHASE2_WEIGHTS[p] for p in mixed_profiles]

    for idx, c_idx in enumerate(class_plan):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (cell_w + gap)
        y0 = header_h + pad + r * (cell_h + gap)

        if set_name == "mixed":
            prof = rng.choices(mixed_profiles, weights=mixed_weights, k=1)[0]
        else:
            prof = set_name

        arr = render_gdt_symbol_sample(c_idx, rng, font_glyphs, profile_name=prof)
        if paper_style:
            arr_u8 = np.clip((1.0 - arr) * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            arr_u8 = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)

        tile_img = Image.fromarray(arr_u8, mode="L").convert("RGB")
        if tile_px != 32:
            tile_img = tile_img.resize((tile_px, tile_px), resample=Image.Resampling.NEAREST)

        # Horní štítek buňky (krátký kód třídy, nikdy nepřekrývá samotný 32×32 symbol)
        draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + label_h - 1], fill=cap_bg)
        short_code = GDT_SHORT_CODES.get(GDT_CLASSES[c_idx][0], "?")
        label_txt = f"{short_code} · {prof[0].upper()}" if set_name == "mixed" else short_code
        draw.text((x0 + 3, y0 + 1), label_txt, fill=cap_fg, font=cap_font)

        sheet.paste(tile_img, (x0, y0 + label_h))
        draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + cell_h - 1], outline=border_col, width=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(str(out_path), format="PNG", optimize=True)
    return out_path


def generate_all_sample_sheets(
    sets: list[str],
    out_dir: Path,
    rows: int = 20,
    cols: int = 25,
    scale: int = 2,
    seed: int = 42,
    order: str = "by-class",
    paper_style: bool = False,
    allow_download_fonts: bool = True,
    font_map_path: Path | None = None,
) -> list[Path]:
    font_glyphs = _discover_font_glyphs(allow_download=allow_download_fonts, font_map_path=font_map_path)
    total_font_variants = sum(len(v) for k, v in font_glyphs.items() if k != NON_GDT_INDEX)
    print(f"Nalezeno {total_font_variants} fontových variant glyfů ISO 1101.")

    outputs: list[Path] = []
    for i, set_name in enumerate(sets):
        out_path = out_dir / f"gdt_samples_{set_name}_{rows}x{cols}.png"
        generate_sample_sheet(
            set_name=set_name,
            out_path=out_path,
            font_glyphs=font_glyphs,
            rows=rows,
            cols=cols,
            scale=scale,
            seed=seed + i * 100,
            order=order,
            paper_style=paper_style,
        )
        print(f"  Uložen sample sheet: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
        outputs.append(out_path)
    return outputs


# ---------------------------------------------------------------------------
# ONNX serializer & CNN training (PyTorch imported lazily only when training)
# ---------------------------------------------------------------------------

def _varint(val: int) -> bytes:
    if val < 0:
        val = (1 << 64) + val
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _tag(field_no: int, wire_type: int) -> bytes:
    return _varint((field_no << 3) | wire_type)


def _bytes_field(field_no: int, data: bytes) -> bytes:
    return _tag(field_no, 2) + _varint(len(data)) + data


def _str_field(field_no: int, text: str) -> bytes:
    return _bytes_field(field_no, text.encode("utf-8"))


def _int_field(field_no: int, val: int) -> bytes:
    return _tag(field_no, 0) + _varint(val)


def _float_field(field_no: int, val: float) -> bytes:
    return _tag(field_no, 5) + struct.pack("<f", float(val))


def _packed_ints_field(field_no: int, vals: list[int]) -> bytes:
    return _bytes_field(field_no, b"".join(_varint(v) for v in vals))


def _attr_int(name: str, val: int) -> bytes:
    return _str_field(1, name) + _int_field(3, val) + _int_field(20, 2)


def _attr_float(name: str, val: float) -> bytes:
    return _str_field(1, name) + _float_field(2, val) + _int_field(20, 1)


def _attr_ints(name: str, vals: list[int]) -> bytes:
    return _str_field(1, name) + _packed_ints_field(8, vals) + _int_field(20, 7)


def _tensor_proto(name: str, arr: np.ndarray) -> bytes:
    arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
    return (
        _packed_ints_field(1, list(arr_f32.shape))
        + _int_field(2, 1)
        + _str_field(8, name)
        + _bytes_field(9, arr_f32.tobytes())
    )


def _value_info_proto(name: str, dims: list[int | str]) -> bytes:
    dim_msgs = [
        _bytes_field(1, _int_field(1, d) if isinstance(d, int) else _str_field(2, str(d)))
        for d in dims
    ]
    tensor_type = _int_field(1, 1) + _bytes_field(2, b"".join(dim_msgs))
    return _str_field(1, name) + _bytes_field(2, _bytes_field(1, tensor_type))


def _node_proto(op_type: str, inputs: list[str], outputs: list[str], name: str, attrs: list[bytes] | None = None) -> bytes:
    msg = bytearray()
    for inp in inputs:
        msg += _str_field(1, inp)
    for out in outputs:
        msg += _str_field(2, out)
    msg += _str_field(3, name)
    msg += _str_field(4, op_type)
    if attrs:
        for a in attrs:
            msg += _bytes_field(5, a)
    return bytes(msg)


def train_and_export(allow_download_fonts: bool = True, font_map_path: Path | None = None):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.nn.utils.fusion import fuse_conv_bn_eval
    from torch.utils.data import DataLoader, TensorDataset

    class GdtCnn(nn.Module):
        """Rozšířená 3vrstvá CNN (24 -> 48 -> 96 kanálů, ~215 KB ONNX) odolná vůči kombinacím vad."""

        def __init__(self, num_classes: int = 15):
            super().__init__()
            self.conv1 = nn.Conv2d(1, 24, kernel_size=3, padding=1)
            self.bn1 = nn.BatchNorm2d(24)
            self.conv2 = nn.Conv2d(24, 48, kernel_size=3, padding=1)
            self.bn2 = nn.BatchNorm2d(48)
            self.conv3 = nn.Conv2d(48, 96, kernel_size=3, padding=1)
            self.bn3 = nn.BatchNorm2d(96)
            self.drop = nn.Dropout(0.15)
            self.fc = nn.Linear(96, num_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = F.max_pool2d(F.relu(self.bn1(self.conv1(x))), 2)
            x = F.max_pool2d(F.relu(self.bn2(self.conv2(x))), 2)
            x = F.relu(self.bn3(self.conv3(x)))
            x = x.mean(dim=(-2, -1))
            x = self.drop(x)
            return self.fc(x)

    def export_to_onnx(model: GdtCnn, out_path: Path):
        model.eval()
        c1 = fuse_conv_bn_eval(model.conv1, model.bn1)
        c2 = fuse_conv_bn_eval(model.conv2, model.bn2)
        c3 = fuse_conv_bn_eval(model.conv3, model.bn3)
        fc = model.fc

        initializers = [
            _tensor_proto("c1.weight", c1.weight.detach().cpu().numpy()),
            _tensor_proto("c1.bias", c1.bias.detach().cpu().numpy()),
            _tensor_proto("c2.weight", c2.weight.detach().cpu().numpy()),
            _tensor_proto("c2.bias", c2.bias.detach().cpu().numpy()),
            _tensor_proto("c3.weight", c3.weight.detach().cpu().numpy()),
            _tensor_proto("c3.bias", c3.bias.detach().cpu().numpy()),
            _tensor_proto("fc.weight", fc.weight.detach().cpu().numpy()),
            _tensor_proto("fc.bias", fc.bias.detach().cpu().numpy()),
        ]
        conv_attrs = [_attr_ints("kernel_shape", [3, 3]), _attr_ints("pads", [1, 1, 1, 1]), _attr_ints("strides", [1, 1])]
        pool_attrs = [_attr_ints("kernel_shape", [2, 2]), _attr_ints("strides", [2, 2])]
        nodes = [
            _node_proto("Conv", ["input", "c1.weight", "c1.bias"], ["c1_out"], "Conv_1", conv_attrs),
            _node_proto("Relu", ["c1_out"], ["r1_out"], "Relu_1"),
            _node_proto("MaxPool", ["r1_out"], ["p1_out"], "MaxPool_1", pool_attrs),
            _node_proto("Conv", ["p1_out", "c2.weight", "c2.bias"], ["c2_out"], "Conv_2", conv_attrs),
            _node_proto("Relu", ["c2_out"], ["r2_out"], "Relu_2"),
            _node_proto("MaxPool", ["r2_out"], ["p2_out"], "MaxPool_2", pool_attrs),
            _node_proto("Conv", ["p2_out", "c3.weight", "c3.bias"], ["c3_out"], "Conv_3", conv_attrs),
            _node_proto("Relu", ["c3_out"], ["r3_out"], "Relu_3"),
            _node_proto("GlobalAveragePool", ["r3_out"], ["gap_out"], "GlobalAveragePool_1"),
            _node_proto("Flatten", ["gap_out"], ["flat_out"], "Flatten_1", [_attr_int("axis", 1)]),
            _node_proto("Gemm", ["flat_out", "fc.weight", "fc.bias"], ["logits"], "Gemm_1", [_attr_float("alpha", 1.0), _attr_float("beta", 1.0), _attr_int("transB", 1)]),
        ]
        graph_msg = bytearray()
        for n in nodes:
            graph_msg += _bytes_field(1, n)
        graph_msg += _str_field(2, "gdt_iso1101_cnn")
        for init in initializers:
            graph_msg += _bytes_field(5, init)
        graph_msg += _bytes_field(11, _value_info_proto("input", ["batch", 1, 32, 32]))
        graph_msg += _bytes_field(12, _value_info_proto("logits", ["batch", len(GDT_CLASSES)]))

        model_msg = bytearray()
        model_msg += _int_field(1, 8)
        model_msg += _str_field(2, "drw_balloon")
        model_msg += _str_field(3, "1.3")
        model_msg += _int_field(5, 1)
        model_msg += _bytes_field(7, bytes(graph_msg))
        model_msg += _bytes_field(8, _int_field(2, 13))

        out_path.write_bytes(bytes(model_msg))

    def build_mixed_dataset(
        samples_per_class: int,
        seed: int,
        font_glyphs: dict[int, list[tuple[ImageFont.FreeTypeFont, str]]],
        weights: dict[str, float],
    ):
        rng = random.Random(seed)
        np.random.seed(seed)
        profiles = list(weights.keys())
        probs = [weights[p] for p in profiles]
        xs, ys = [], []
        for c_idx in range(len(GDT_CLASSES)):
            for _ in range(samples_per_class):
                prof = rng.choices(profiles, weights=probs, k=1)[0]
                xs.append(render_gdt_symbol_sample(c_idx, rng, font_glyphs, profile_name=prof))
                ys.append(c_idx)
        return torch.from_numpy(np.stack(xs)[:, None, :, :]), torch.tensor(ys, dtype=torch.long)

    def build_profile_dataset(
        samples_per_class: int,
        seed: int,
        font_glyphs: dict[int, list[tuple[ImageFont.FreeTypeFont, str]]],
        profile_name: str,
    ):
        rng = random.Random(seed)
        np.random.seed(seed)
        xs, ys = [], []
        for c_idx in range(len(GDT_CLASSES)):
            for _ in range(samples_per_class):
                xs.append(render_gdt_symbol_sample(c_idx, rng, font_glyphs, profile_name=profile_name))
                ys.append(c_idx)
        return torch.from_numpy(np.stack(xs)[:, None, :, :]), torch.tensor(ys, dtype=torch.long)

    def _evaluate_confusion(model: GdtCnn, val_sets: dict[str, tuple[torch.Tensor, torch.Tensor]]):
        model.eval()
        print("\n--- Stratifikovaná validace podle úrovně poškození ---")
        with torch.no_grad():
            for prof_name, (vx, vy) in val_sets.items():
                preds = model(vx).argmax(dim=1)
                acc = (preds == vy).float().mean().item()
                print(f"  Sada [{prof_name:13s}]: {acc * 100:6.2f} %  ({vx.shape[0]} vzorků)")

                if prof_name in ("hard", "extreme_combo"):
                    pair_counts: dict[tuple[int, int], int] = {}
                    for t_idx, p_idx in zip(vy.tolist(), preds.tolist()):
                        if t_idx != p_idx:
                            pair_counts[(t_idx, p_idx)] = pair_counts.get((t_idx, p_idx), 0) + 1
                    top_pairs = sorted(pair_counts.items(), key=lambda kv: kv[1], reverse=True)[:4]
                    if top_pairs:
                        desc = ", ".join(
                            f"{GDT_CLASSES[t][1] or GDT_CLASSES[t][0]}->{GDT_CLASSES[p][1] or GDT_CLASSES[p][0]} ({cnt}x)"
                            for (t, p), cnt in top_pairs
                        )
                        print(f"    Nejčastější záměny: {desc}")

    font_glyphs = _discover_font_glyphs(allow_download=allow_download_fonts, font_map_path=font_map_path)
    total_font_variants = sum(len(v) for k, v in font_glyphs.items() if k != NON_GDT_INDEX)
    print(f"Nalezeno {total_font_variants} fontových variant glyfů ISO 1101.")

    print("Generuji trénovací sady (Fáze 1: základní tvary, Fáze 2: kombinace vad)...")
    X_tr1, Y_tr1 = build_mixed_dataset(
        1800, seed=42, font_glyphs=font_glyphs, weights={"clean": 0.45, "medium": 0.40, "hard": 0.15}
    )
    X_tr2, Y_tr2 = build_mixed_dataset(
        2400,
        seed=99,
        font_glyphs=font_glyphs,
        weights=MIXED_PHASE2_WEIGHTS,
    )

    val_sets = {
        prof: build_profile_dataset(250, seed=1000 + idx, font_glyphs=font_glyphs, profile_name=prof)
        for idx, prof in enumerate(SEVERITY_PROFILES.keys())
    }

    model = GdtCnn(num_classes=len(GDT_CLASSES))
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=28)

    loader1 = DataLoader(TensorDataset(X_tr1, Y_tr1), batch_size=256, shuffle=True)
    loader2 = DataLoader(TensorDataset(X_tr2, Y_tr2), batch_size=256, shuffle=True)

    for epoch in range(1, 29):
        model.train()
        active_loader = loader1 if epoch <= 10 else loader2
        for bx, by in active_loader:
            opt.zero_grad()
            loss = F.cross_entropy(model(bx), by)
            loss.backward()
            opt.step()
        sched.step()
        if epoch in (10, 20, 28):
            model.eval()
            with torch.no_grad():
                acc_med = (model(val_sets["medium"][0]).argmax(dim=1) == val_sets["medium"][1]).float().mean().item()
                acc_hard = (model(val_sets["hard"][0]).argmax(dim=1) == val_sets["hard"][1]).float().mean().item()
            print(f"  Epocha {epoch:2d}/28 — medium: {acc_med * 100:.2f} % | hard: {acc_hard * 100:.2f} %")

    _evaluate_confusion(model, val_sets)

    out_file = Path(__file__).resolve().parent.parent / "assets" / "gdt_classifier.onnx"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    export_to_onnx(model, out_file)
    print(f"\nNový model uložen: {out_file} ({out_file.stat().st_size / 1024:.1f} KB)")


def main():
    parser = argparse.ArgumentParser(
        description="Train GD&T CNN classifier or export 20x25 synthetic sample sheets for visual inspection."
    )
    parser.add_argument(
        "--sample-sheet",
        action="store_true",
        help="Generate visual sample-sheet PNGs (skip training; does not require PyTorch).",
    )
    parser.add_argument(
        "--sets",
        nargs="+",
        choices=["clean", "medium", "hard", "extreme_combo", "mixed"],
        default=["clean", "medium", "hard", "extreme_combo", "mixed"],
        help="Which degradation sets to render as sample sheets.",
    )
    parser.add_argument("--rows", type=int, default=20, help="Number of grid rows (default: 20).")
    parser.add_argument("--cols", type=int, default=25, help="Number of grid columns (default: 25).")
    parser.add_argument(
        "--scale",
        type=int,
        default=2,
        help="Nearest-neighbor upscale factor for 32x32 tiles (default: 2 -> 64x64 px per tile).",
    )
    parser.add_argument(
        "--order",
        choices=["by-class", "random"],
        default="by-class",
        help="Arrange tiles grouped by class or shuffled randomly (default: by-class).",
    )
    parser.add_argument(
        "--paper",
        action="store_true",
        help="Render black ink on white paper instead of raw white-on-black CNN input.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "gdt_samples",
        help="Output folder for generated sample sheets (default: ./gdt_samples).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible sheets.")
    parser.add_argument(
        "--no-download-fonts",
        action="store_true",
        help="Skip downloading open TTF fonts (use locally installed fonts + parametric drawings only).",
    )
    parser.add_argument(
        "--font-map",
        type=Path,
        default=None,
        help=f"Optional path to a JSON font mapping table (default: ./{DEFAULT_FONT_MAP_NAME} if present).",
    )
    args = parser.parse_args()

    if args.sample_sheet:
        generate_all_sample_sheets(
            sets=args.sets,
            out_dir=args.out_dir,
            rows=max(1, args.rows),
            cols=max(1, args.cols),
            scale=max(1, args.scale),
            seed=args.seed,
            order=args.order,
            paper_style=args.paper,
            allow_download_fonts=not args.no_download_fonts,
            font_map_path=args.font_map,
        )
    else:
        train_and_export(
            allow_download_fonts=not args.no_download_fonts,
            font_map_path=args.font_map,
        )


if __name__ == "__main__":
    main()
