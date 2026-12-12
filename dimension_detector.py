import dataclasses
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import pypdfium2 as pdfium

try:
    from rapidocr_onnxruntime import RapidOCR as _RapidOCR
except Exception:
    _RapidOCR = None

try:
    import onnxruntime as _ort
except Exception:
    _ort = None

_ocr_engine: Any = None
_gdt_session: Any = None
_gdt_session_checked: bool = False
last_raw_ocr_spans: list[tuple[str, float]] = []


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
    ("non_gdt", "", ""),
]

_UNICODE_GDT_MAP: dict[str, tuple[str, str]] = {
    "⏤": ("⏤", "Přímost"),
    "⏥": ("⏥", "Rovinnost"),
    "○": ("○", "Kruhovitost"),
    "⌭": ("⌭", "Válcovitost"),
    "⌒": ("⌒", "Profil čáry"),
    "⌓": ("⌓", "Profil plochy"),
    "∥": ("∥", "Rovnoběžnost"),
    "⊥": ("⊥", "Kolmost"),
    "∠": ("∠", "Sklon"),
    "⌖": ("⌖", "Poloha"),
    "◎": ("◎", "Souosost"),
    "⌯": ("⌯", "Souměrnost"),
    "↗": ("↗", "Jednoduché házení"),
    "⌰": ("⌰", "Celkové házení"),
}

# Znaky, které OCR běžně vrátí jako artefakt při pokusu přečíst grafický GD&T symbol v levé buňce
_OCR_GDT_NOISE_TOKENS = {
    "O", "o", "0", "Q", "Ø", "L", "I", "l", "|", "/", "\\", "+", "T", "U", "C", "D", "V", "Z", "X",
    "OO", "00", "//", "||", "IO", "OI", "LO",
}


def is_raster_ocr_available() -> bool:
    return _RapidOCR is not None


def is_gdt_onnx_available() -> bool:
    return _get_gdt_session() is not None


def _get_ocr_engine():
    global _ocr_engine
    if _ocr_engine is None and _RapidOCR is not None:
        _ocr_engine = _RapidOCR()
    return _ocr_engine


def _get_gdt_session():
    global _gdt_session, _gdt_session_checked
    if _gdt_session_checked:
        return _gdt_session
    _gdt_session_checked = True
    if _ort is None:
        return None
    model_path = Path(__file__).resolve().parent / "gdt_classifier.onnx"
    if not model_path.is_file():
        return None
    try:
        _gdt_session = _ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    except Exception:
        _gdt_session = None
    return _gdt_session


def _resize_bilinear_32(img: np.ndarray) -> np.ndarray:
    """Čistě NumPy bilineární převzorkování 2D pole na 32×32."""
    h, w = img.shape
    if h == 32 and w == 32:
        return img.astype(np.float32)
    y_coords = np.linspace(0.0, max(0.0, h - 1.0), 32)
    x_coords = np.linspace(0.0, max(0.0, w - 1.0), 32)
    y0 = np.floor(y_coords).astype(np.int32)
    x0 = np.floor(x_coords).astype(np.int32)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (y_coords - y0)[:, None]
    wx = (x_coords - x0)[None, :]
    top = img[y0][:, x0] * (1.0 - wx) + img[y0][:, x1] * wx
    bot = img[y1][:, x0] * (1.0 - wx) + img[y1][:, x1] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def classify_gdt_cell_onnx(
    gray_img: np.ndarray | None,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> tuple[str, str, float] | None:
    """
    Klasifikuje výřez levé buňky GD&T rámečku přes gdt_classifier.onnx.
    Vrací (symbol, český_název, confidence) nebo None při nízké jistotě / třídě non_gdt.
    """
    session = _get_gdt_session()
    if session is None or gray_img is None:
        return None

    h_img, w_img = gray_img.shape
    ix0 = max(0, int(round(x0)))
    iy0 = max(0, int(round(y0)))
    ix1 = min(w_img, int(round(x1)))
    iy1 = min(h_img, int(round(y1)))
    if ix1 - ix0 < 6 or iy1 - iy0 < 6:
        return None

    patch = gray_img[iy0:iy1, ix0:ix1].astype(np.float32)
    inv = np.clip(255.0 - patch, 0.0, 255.0)

    ph, pw = inv.shape
    mx = max(1, int(round(pw * 0.13)))
    my = max(1, int(round(ph * 0.13)))
    inner = inv[my : ph - my, mx : pw - mx] if (pw - 2 * mx >= 6 and ph - 2 * my >= 6) else inv

    ih, iw = inner.shape
    side = max(ih, iw) + 4
    sq = np.zeros((side, side), dtype=np.float32)
    oy = (side - ih) // 2
    ox = (side - iw) // 2
    sq[oy : oy + ih, ox : ox + iw] = inner

    resized = _resize_bilinear_32(sq) / 255.0
    max_val = float(resized.max())
    if max_val < 0.08:
        return None
    resized = np.clip(resized / max_val, 0.0, 1.0)

    inp = resized[None, None, :, :].astype(np.float32)
    input_name = session.get_inputs()[0].name
    logits = session.run(None, {input_name: inp})[0][0]
    exp_l = np.exp(logits - np.max(logits))
    probs = exp_l / np.sum(exp_l)

    best_idx = int(np.argmax(probs))
    conf = float(probs[best_idx])
    cname, sym, cz_name = GDT_CLASSES[best_idx]
    if cname == "non_gdt" or conf < 0.50:
        return None
    return (sym, cz_name, conf)


def _locate_gdt_symbol_cell(
    gray_img: np.ndarray | None,
    val_x0: float,
    val_cy: float,
    text_h: float,
) -> tuple[tuple[float, float, float, float] | None, bool]:
    """
    Najde v rastru přesné hranice levé buňky se symbolem GD&T (hledáním horní/dolní
    hrany rámečku a dvou svislých čar vlevo od textu tolerance).
    Vrací (box_4tuple_or_None, confirmed_by_frame_lines).
    """
    if gray_img is None:
        fh = text_h * 1.9
        x1 = val_x0 - 0.35 * text_h
        x0 = max(0.0, x1 - fh)
        return (x0, val_cy - fh * 0.5, x1, val_cy + fh * 0.5), False

    h_img, w_img = gray_img.shape
    ink = ((255.0 - gray_img) > 55.0).astype(np.float32)

    search_r = int(round(text_h * 1.55))
    y_min = max(0, int(round(val_cy - search_r)))
    y_max = min(h_img, int(round(val_cy + search_r)))
    x_probe0 = max(0, int(round(val_x0 - text_h * 0.3)))
    x_probe1 = min(w_img, int(round(val_x0 + text_h * 1.6)))
    if y_max - y_min < 6 or x_probe1 - x_probe0 < 4:
        return None, False

    row_prof = ink[y_min:y_max, x_probe0:x_probe1].mean(axis=1)
    mid = int(round(val_cy)) - y_min
    top_candidates = [y for y in range(0, max(1, mid - 2)) if row_prof[y] > 0.60]
    bot_candidates = [y for y in range(min(len(row_prof) - 1, mid + 3), len(row_prof)) if row_prof[y] > 0.60]
    if not top_candidates or not bot_candidates:
        fh = text_h * 1.9
        x1 = val_x0 - 0.35 * text_h
        x0 = max(0.0, x1 - fh)
        return (x0, val_cy - fh * 0.5, x1, val_cy + fh * 0.5), False

    fy0 = float(y_min + top_candidates[-1])
    fy1 = float(y_min + bot_candidates[0])
    fh = max(8.0, fy1 - fy0)
    iy0 = max(0, int(round(fy0 + 1)))
    iy1 = min(h_img, int(round(fy1)))
    if iy1 - iy0 < 6:
        return None, False

    scan_x0 = max(0, int(round(val_x0 - fh * 3.8)))
    scan_x1 = min(w_img, int(round(val_x0 + 3)))
    if scan_x1 - scan_x0 < 8:
        return None, False

    col_prof = ink[iy0:iy1, scan_x0:scan_x1].mean(axis=0)
    v_lines = [scan_x0 + idx for idx, v in enumerate(col_prof) if v > 0.68]
    clusters: list[list[int]] = []
    for x in v_lines:
        if not clusters or x > clusters[-1][-1] + 2:
            clusters.append([x])
        else:
            clusters[-1].append(x)
    line_xs = [sum(c) / len(c) for c in clusters if c[0] <= val_x0 + 2.0]

    if len(line_xs) >= 2:
        div_x = line_xs[-1]
        left_x = line_xs[-2]
        cell_w = div_x - left_x
        if 0.62 * fh <= cell_w <= 1.70 * fh:
            return (left_x, fy0, div_x, fy1), True

    x1 = val_x0 - 0.35 * text_h
    x0 = max(0.0, x1 - fh)
    return (x0, fy0, x1, fy1), False


@dataclasses.dataclass
class DetectedDimension:
    uid: str
    rect: tuple[float, float, float, float]  # (x, y, w, h) v souřadnicích plátna (px)
    raw_text: str
    kind: str  # "dimension", "gdt", "thread", "surface", "chamfer"
    nominal: str
    tol_upper: str
    tol_lower: str
    zone: str
    angle_deg: float = 0.0
    source: str = "vector"
    confidence: float = 1.0


@dataclasses.dataclass
class _RawSpan:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    angle_deg: float = 0.0
    source: str = "vector"
    confidence: float = 1.0
    nx0: float = 0.0
    ny0: float = 0.0
    nx1: float = 0.0
    ny1: float = 0.0

    @property
    def w(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def h(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def cx(self) -> float:
        return 0.5 * (self.x0 + self.x1)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y0 + self.y1)


def compute_iso_zone(nx: float, ny: float) -> str:
    """Vypočte zónu dle ISO 5457 (řádky A–F shora dolů, sloupce 1–8 zleva doprava)."""
    col = min(8, max(1, int(nx * 8.0) + 1))
    row_idx = min(5, max(0, int(ny * 6.0)))
    return f"{'ABCDEF'[row_idx]}{col}"


def normalize_cad_ocr_text(raw: str) -> str:
    """
    Opraví typické záměny rastrového OCR u strojírenských kót a tolerancí:
    - '4x 0 9 H13' / '4* O 9 H13' -> '4× Ø 9 H13'
    - '14 +0,1/Ø' / '14 +0,1/O' / '14 +0,1/' / '14+0,1/0' -> '14 +0,1/0'
    - '0 0,02' / 'O 0,02' -> 'Ø 0,02'
    - '10 J59' -> '10 JS9'
    """
    t = " ".join(raw.strip().split())
    if not t:
        return ""

    # 1. Násobnost děr/prvků: '4x', '4X', '4*' na začátku -> '4×'
    t = re.sub(r"^(\d+)\s*[xX*]\s*", r"\1× ", t)

    # 2. Značka průměru Ø zaměněná OCR za '0', 'O', 'o', 'Q', 'Φ', '⌀' před číslicí
    t = re.sub(r"(^|×\s*)[0OoQΦ⌀]\s+(?=\d)", r"\1Ø ", t)
    t = re.sub(r"(^|×\s*)[OoQΦ⌀](?=\d)", r"\1Ø ", t)
    t = re.sub(r"(^|×\s*)0(?=[1-9]\d*(?:\s|$))", r"\1Ø ", t)

    # 3. Nula v asymetrické toleranci přeškrtnutá šrafováním nebo obrysovou čárou:
    #    - '+0,1/0/' -> '+0,1/0' (přidané lomítko od šikmé čáry za nulou)
    #    - '+0,1/Ø', '+0,1/O', '+0,1/)', '+0,1/|', '+0,1/l', '+0,1/c', '+0,1/?' -> '+0,1/0'
    #    - '+0,1/' na konci (kdy šikmá čára pohltila koncovou 0) -> '+0,1/0'
    t = re.sub(r"([+-]?\s*\d+(?:[.,]\d+)?\s*/\s*0)[/\\|Il)]+(?=\s|$)", r"\1", t)
    t = re.sub(r"([+-]?\s*\d+(?:[.,]\d+)?\s*/\s*)[ØOoQDU(%)|Il/\\cCeG?]+(?=\s|$)", r"\g<1>0", t)
    t = re.sub(r"([+-]?\s*\d+(?:[.,]\d+)?\s*/)\s*$", r"\g<1>0", t)
    t = re.sub(r"(^|\s)[ØOoQDU](\s*/\s*[+-]?\s*\d+(?:[.,]\d+)?)", r"\g<1>0\2", t)

    # 4. Častá záměna 'JS' -> 'J5' u tolerančního pole lícování (např. '10 J59' -> '10 JS9')
    t = re.sub(r"(\d\s*)J5(\d{1,2})\b", r"\1JS\2", t)

    # 4b. Odstranění svislé čáry přečtené mezi nominálem a znaménkem tolerance ('10|-0,05' -> '10 -0,05')
    t = re.sub(r"(\d)\s*[|Il]\s*([+-]\s*\d)", r"\1 \2", t)

    # 5. Oddělení přilepeného lícování ('10JS9' -> '10 JS9', 'Ø35H7' -> 'Ø 35 H7')
    t = re.sub(
        r"^(?:(\d+\s*×)\s*)?([ØR])?(\d+(?:[.,]\d+)?)\s*([A-Za-z]{1,2}\d{1,2}(?:/[A-Za-z]{1,2}\d{1,2})?)$",
        lambda m: " ".join(p for p in [m.group(1), m.group(2), m.group(3), m.group(4)] if p),
        t,
    )

    return " ".join(t.split())


_RE_GRID_LABEL = re.compile(r"^(?:[A-H]|[1-9]|1[0-6])$")
_RE_TITLEBLOCK_KW = re.compile(
    r"(?:ISO\s*2768|ISO\s*13715|ISO\s*7200|EN\s*10025|"
    r"Měřítko|Scale|Materiál|Material|Polotovar|Stock|Hmotnost|Mass|"
    r"Kreslil|Drawn|Schválil|Approved|Revize|Rev\.|Formát|Size|List|Sheet|"
    r"Název|Part\s*Title|Číslo\s*výkresu|Drawing\s*No|Tepelné|Povrchová|"
    r"Všeob\.|Gen\.\s*tol|Hrany\s*/\s*Edges|Drsnost\s*/\s*Surface|"
    r"^\d+\s*:\s*\d+$|^A[0-4]$|^\d+\s*/\s*\d+$)",
    re.IGNORECASE,
)
_RE_NOTE_LINE = re.compile(
    r"(?:TECHNICKÉ\s+POŽADAVKY|TECHNICAL\s+NOTES|GENERAL\s+NOTES|"
    r"^\d+\.\s+[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ]|^ŘEZ\s+[A-Z]|^SECTION\s+[A-Z]|^DETAIL\s+[A-Z])",
    re.IGNORECASE,
)


def _is_boilerplate(span: _RawSpan, filter_border: bool = True, filter_titleblock: bool = True) -> bool:
    txt = span.text.strip()
    if not txt:
        return True

    ncx = 0.5 * (span.nx0 + span.nx1)
    ncy = 0.5 * (span.ny0 + span.ny1)

    if filter_border:
        in_border = ncx < 0.048 or ncx > 0.976 or ncy < 0.036 or ncy > 0.964
        if in_border and (_RE_GRID_LABEL.match(txt) or len(txt) <= 2):
            return True

    if filter_titleblock:
        in_tb_zone = ncx >= 0.52 and ncy >= 0.76
        if in_tb_zone:
            if _RE_TITLEBLOCK_KW.search(txt):
                return True
            if not re.search(r"[±]|(?:\+\d|\-\d)", txt):
                return True

    if _RE_NOTE_LINE.search(txt) or len(txt) > 32:
        return True

    return False


_RE_PREFIX_ONLY = re.compile(r"^(?:\d+\s*[x×]\s*)?(?:[Ø0OoQΦ⌀R□M]|S[ØR])$")
_RE_TOL_ONLY = re.compile(
    r"^(?:[±]\s*\d+(?:[.,]\d+)?|\+/?-\s*\d+(?:[.,]\d+)?|"
    r"[+-]\s*\d+(?:[.,]\d+)?(?:\s*/\s*(?:[+-]?\s*(?:\d+(?:[.,]\d+)?|[ØOoQDU(%)|Il/\\cCeG?]*))?)?)$"
)
_RE_GDT_VAL = re.compile(r"^(?:[ØS]\s*)?\d+[.,]\d+(?:\s*[ⓂⓁⓅⒻ])?$")
_RE_DATUM_CELL = re.compile(r"^[A-Z](?:-[A-Z])?(?:\s*[ⓂⓁ])?$")


def _is_tolerance_only(text: str) -> bool:
    t = text.strip()
    return bool(t) and bool(_RE_TOL_ONLY.match(t))


def _is_zero_or_tol(text: str) -> bool:
    t = text.strip()
    return t in ("0", "O", "Ø") or _is_tolerance_only(t)


def _merge_spans(spans: list[_RawSpan], gray_img: np.ndarray | None = None) -> list[_RawSpan]:
    """Sloučí oddělené prefixy (Ø/R/M), tolerance nad sebou, připojí tolerance k nominálu a složí GD&T rámečky."""
    if not spans:
        return []

    # Fáze 0: Spojení samostatného prefixu ('Ø', '0', 'O', 'R', 'M', '4×') se sousední číslicí (vodorovně i svisle)
    used0 = [False] * len(spans)
    stage0: list[_RawSpan] = []

    for i, pref in enumerate(spans):
        if used0[i]:
            continue
        pt = pref.text.strip()
        if not _RE_PREFIX_ONLY.match(pt):
            continue

        best_j = -1
        best_gap = 1e9
        for j, num in enumerate(spans):
            if i == j or used0[j]:
                continue
            nt = num.text.strip()
            if not re.match(r"^\d", nt):
                continue

            if num.angle_deg < 45:
                gap_x = num.x0 - pref.x1
                dy = abs(num.cy - pref.cy)
                if -0.35 * num.h <= gap_x <= 1.35 * max(pref.h, num.h) and dy <= 0.65 * max(pref.h, num.h):
                    if abs(gap_x) < best_gap:
                        best_gap = abs(gap_x)
                        best_j = j
            else:
                # Svislý text čtený zdola nahoru: 'Ø' leží těsně pod '72' (pref.y0 >= num.y1)
                gap_y = pref.y0 - num.y1
                dx = abs(num.cx - pref.cx)
                if -0.35 * num.w <= gap_y <= 1.35 * max(pref.w, num.w) and dx <= 0.65 * max(pref.w, num.w):
                    if abs(gap_y) < best_gap:
                        best_gap = abs(gap_y)
                        best_j = j

        if best_j != -1:
            num = spans[best_j]
            used0[i] = True
            used0[best_j] = True
            norm_pref = "Ø" if pt in ("0", "O", "o", "Q", "Φ", "⌀") else pt
            sep = "" if norm_pref == "M" else " "
            merged_txt = normalize_cad_ocr_text(f"{norm_pref}{sep}{num.text.strip()}")
            stage0.append(
                _RawSpan(
                    x0=min(pref.x0, num.x0),
                    y0=min(pref.y0, num.y0),
                    x1=max(pref.x1, num.x1),
                    y1=max(pref.y1, num.y1),
                    text=merged_txt,
                    angle_deg=num.angle_deg,
                    source=num.source,
                    confidence=min(pref.confidence, num.confidence),
                    nx0=min(pref.nx0, num.nx0),
                    ny0=min(pref.ny0, num.ny0),
                    nx1=max(pref.nx1, num.nx1),
                    ny1=max(pref.ny1, num.ny1),
                )
            )

    for i, s in enumerate(spans):
        if not used0[i]:
            stage0.append(s)

    used = [False] * len(stage0)
    merged_stage1: list[_RawSpan] = []

    # Fáze 1: Párování horní a dolní tolerance nad sebou (+0,02 / -0,01)
    for i, a in enumerate(stage0):
        if used[i] or not _is_zero_or_tol(a.text):
            continue
        best_j = -1
        best_dist = 1e9
        for j, b in enumerate(stage0):
            if i == j or used[j] or not _is_zero_or_tol(b.text):
                continue
            if a.text.strip() in ("0", "O", "Ø") and b.text.strip() in ("0", "O", "Ø"):
                continue
            if a.angle_deg < 45:
                dy = b.y0 - a.y1
                dx = abs(a.cx - b.cx)
                if -0.25 * a.h <= dy <= 1.25 * max(a.h, b.h) and dx <= 0.95 * max(a.w, b.w):
                    if dy < best_dist:
                        best_dist = dy
                        best_j = j
            else:
                dx = b.x0 - a.x1
                dy = abs(a.cy - b.cy)
                if -0.25 * a.w <= dx <= 1.25 * max(a.w, b.w) and dy <= 0.95 * max(a.h, b.h):
                    if dx < best_dist:
                        best_dist = dx
                        best_j = j

        if best_j != -1:
            b = stage0[best_j]
            used[i] = True
            used[best_j] = True
            ta = "0" if a.text.strip() in ("O", "Ø") else a.text.strip()
            tb = "0" if b.text.strip() in ("O", "Ø") else b.text.strip()
            merged_stage1.append(
                _RawSpan(
                    x0=min(a.x0, b.x0),
                    y0=min(a.y0, b.y0),
                    x1=max(a.x1, b.x1),
                    y1=max(a.y1, b.y1),
                    text=f"{ta}/{tb}",
                    angle_deg=a.angle_deg,
                    source=a.source,
                    confidence=min(a.confidence, b.confidence),
                    nx0=min(a.nx0, b.nx0),
                    ny0=min(a.ny0, b.ny0),
                    nx1=max(a.nx1, b.nx1),
                    ny1=max(a.ny1, b.ny1),
                )
            )

    for i, s in enumerate(stage0):
        if not used[i]:
            merged_stage1.append(s)

    # Fáze 2: Připojení tolerancí k sousední nominální hodnotě
    used2 = [False] * len(merged_stage1)
    merged_stage2: list[_RawSpan] = []

    for i, nom in enumerate(merged_stage1):
        if used2[i] or _is_tolerance_only(nom.text):
            continue
        if not re.search(r"\d", nom.text):
            continue

        attached: list[int] = []
        for j, tol in enumerate(merged_stage1):
            if i == j or used2[j] or not _is_tolerance_only(tol.text):
                continue
            if nom.angle_deg < 45:
                gap_x = tol.x0 - nom.x1
                dy = abs(tol.cy - nom.cy)
                if -0.25 * nom.h <= gap_x <= 2.4 * max(nom.h, tol.h) and dy <= 0.85 * max(nom.h, tol.h):
                    attached.append(j)
            else:
                gap_y = nom.y0 - tol.y1
                dx = abs(tol.cx - nom.cx)
                if -0.25 * nom.w <= gap_y <= 2.4 * max(nom.w, tol.w) and dx <= 0.85 * max(nom.w, tol.w):
                    attached.append(j)

        if attached:
            used2[i] = True
            x0, y0, x1, y1 = nom.x0, nom.y0, nom.x1, nom.y1
            nx0, ny0, nx1, ny1 = nom.nx0, nom.ny0, nom.nx1, nom.ny1
            conf = nom.confidence
            tol_texts = []
            for j in sorted(attached, key=lambda idx: merged_stage1[idx].y0):
                t = merged_stage1[j]
                used2[j] = True
                x0, y0 = min(x0, t.x0), min(y0, t.y0)
                x1, y1 = max(x1, t.x1), max(y1, t.y1)
                nx0, ny0 = min(nx0, t.nx0), min(ny0, t.ny0)
                nx1, ny1 = max(nx1, t.nx1), max(ny1, t.ny1)
                conf = min(conf, t.confidence)
                tol_texts.append(t.text.strip())
            combined_tol = "/".join(tol_texts)
            merged_stage2.append(
                _RawSpan(
                    x0=x0,
                    y0=y0,
                    x1=x1,
                    y1=y1,
                    text=normalize_cad_ocr_text(f"{nom.text.strip()} {combined_tol}"),
                    angle_deg=nom.angle_deg,
                    source=nom.source,
                    confidence=conf,
                    nx0=nx0,
                    ny0=ny0,
                    nx1=nx1,
                    ny1=ny1,
                )
            )

    for i, s in enumerate(merged_stage1):
        if not used2[i]:
            merged_stage2.append(s)

    # Fáze 3: Sloučení buněk GD&T rámečků (včetně více základen A|B|C i tolerancí tvaru bez základny)
    used3 = [False] * len(merged_stage2)
    gdt_spans: list[_RawSpan] = []

    for i, a in enumerate(merged_stage2):
        if used3[i]:
            continue
        txt_a = a.text.strip()
        if _RE_GDT_VAL.match(txt_a):
            datum_indices: list[int] = []
            cursor_x1 = a.x1
            while True:
                best_dat = -1
                best_gap = 1e9
                for j, b in enumerate(merged_stage2):
                    if i == j or used3[j] or j in datum_indices:
                        continue
                    if _RE_DATUM_CELL.match(b.text.strip()):
                        gap_x = b.x0 - cursor_x1
                        dy = abs(b.cy - a.cy)
                        if 0 <= gap_x <= 3.4 * a.h and dy <= 0.55 * a.h and gap_x < best_gap:
                            best_gap = gap_x
                            best_dat = j
                if best_dat == -1:
                    break
                datum_indices.append(best_dat)
                cursor_x1 = merged_stage2[best_dat].x1

            cell_box, frame_confirmed = _locate_gdt_symbol_cell(gray_img, a.x0, a.cy, a.h)
            is_gdt_candidate = bool(datum_indices) or frame_confirmed

            if is_gdt_candidate and cell_box is not None:
                sym_cell_x0, frame_y0, sym_cell_x1, frame_y1 = cell_box
                sym_str = ""
                sym_span_idx = -1
                noise_span_indices: list[int] = []

                for j, s_left in enumerate(merged_stage2):
                    if i == j or used3[j] or j in datum_indices:
                        continue
                    st = s_left.text.strip()
                    in_left_zone = (
                        abs(s_left.cy - a.cy) <= 0.65 * a.h
                        and -0.4 * a.h <= (a.x0 - s_left.x1) <= 3.8 * a.h
                    )
                    if not in_left_zone:
                        continue
                    if st in _UNICODE_GDT_MAP:
                        sym_str, _ = _UNICODE_GDT_MAP[st]
                        sym_span_idx = j
                        sym_cell_x0 = min(sym_cell_x0, s_left.x0)
                        break
                    if st in _OCR_GDT_NOISE_TOKENS:
                        noise_span_indices.append(j)
                        sym_cell_x0 = min(sym_cell_x0, s_left.x0 - 0.25 * a.h)

                onnx_conf = 1.0
                if not sym_str:
                    pred = classify_gdt_cell_onnx(gray_img, sym_cell_x0, frame_y0, sym_cell_x1, frame_y1)
                    if pred is not None:
                        sym_str, _, onnx_conf = pred

                if not datum_indices and not sym_str:
                    continue

                used3[i] = True
                if sym_span_idx != -1:
                    used3[sym_span_idx] = True
                for nj in noise_span_indices:
                    used3[nj] = True

                x0, y0, x1, y1 = sym_cell_x0, frame_y0, a.x1, frame_y1
                nx0, ny0, nx1, ny1 = a.nx0, a.ny0, a.nx1, a.ny1
                conf = min(a.confidence, onnx_conf)
                datums_txt = []
                for dj in datum_indices:
                    b = merged_stage2[dj]
                    used3[dj] = True
                    x1 = max(x1, b.x1 + 0.35 * b.h)
                    y0 = min(y0, b.y0 - 0.15 * a.h)
                    y1 = max(y1, b.y1 + 0.15 * a.h)
                    nx0, ny0 = min(nx0, b.nx0), min(ny0, b.ny0)
                    nx1, ny1 = max(nx1, b.nx1), max(ny1, b.ny1)
                    conf = min(conf, b.confidence)
                    datums_txt.append(b.text.strip())

                prefix = f"GD&T {sym_str}" if sym_str else "GD&T"
                datum_part = f" [{'|'.join(datums_txt)}]" if datums_txt else ""
                gdt_spans.append(
                    _RawSpan(
                        x0=max(0.0, x0),
                        y0=max(0.0, y0),
                        x1=x1,
                        y1=y1,
                        text=f"{prefix} {txt_a}{datum_part}",
                        angle_deg=a.angle_deg,
                        source=a.source,
                        confidence=conf,
                        nx0=nx0,
                        ny0=ny0,
                        nx1=nx1,
                        ny1=ny1,
                    )
                )

    final_spans: list[_RawSpan] = list(gdt_spans)
    for i, a in enumerate(merged_stage2):
        if not used3[i]:
            final_spans.append(a)

    return final_spans


_RE_GDT_CHARS = re.compile(r"[⏤⏥○⌭⌒⌓∥⊥∠⌖◎⌯↗⌰]|^GD&T\b")
_RE_GDT_PARSE = re.compile(
    r"^GD&T\s*(?P<sym>[⏤⏥○⌭⌒⌓∥⊥∠⌖◎⌯↗⌰])?\s*(?P<tol>.+?)(?:\s*\[(?P<dat>[^\]]+)\])?$"
)
_RE_SURFACE = re.compile(r"^(?:R[az]\s*\d+(?:[.,]\d+)?|N\d{1,2})$", re.IGNORECASE)
_RE_THREAD = re.compile(
    r'^(?:\d+\s*[x×]\s*)?(?:M\d+(?:[.,]\d+)?(?:\s*[x×]\s*\d+(?:[.,]\d+)?)?(?:\s*[-–]\s*\d+[A-Za-z]\d?[A-Za-z]?)?|G\s*\d+(?:/\d+)?"?|Tr\s*\d+.*)$',
    re.IGNORECASE,
)
_RE_CHAMFER = re.compile(r"^\d+(?:[.,]\d+)?\s*[x×]\s*45°?$")

_RE_BILATERAL = re.compile(
    r"^(?P<nom>.+?)\s*(?:[±]|\+/?-)\s*(?P<val>\d+(?:[.,]\d+)?(?:°\d+'?)?)$"
)
_RE_ASYM_SIGNED = re.compile(
    r"^(?P<nom>.+?)\s*(?P<up>[+-]\s*\d+(?:[.,]\d+)?)\s*/\s*(?P<lo>[+-]?\s*\d+(?:[.,]\d+)?)$"
)
_RE_ASYM_SPACED = re.compile(
    r"^(?P<nom>.+?)\s+(?P<up>[+-]?\s*\d+(?:[.,]\d+)?)\s*/\s*(?P<lo>[+-]?\s*\d+(?:[.,]\d+)?)$"
)
_RE_SINGLE_DEV = re.compile(
    r"^(?P<nom>.+?)\s*(?P<dev>[+-]\s*\d+(?:[.,]\d+)?)$"
)
_RE_ISO_FIT = re.compile(
    r"^(?P<nom>(?:\d+\s*[x×]\s*)?[ØR]?\s*\d+(?:[.,]\d+)?)\s*(?P<fit>[A-Za-z]{1,2}\d{1,2}(?:/[A-Za-z]{1,2}\d{1,2})?)$"
)
_RE_PLAIN_DIM = re.compile(
    r"^(?:\d+\s*[x×]\s*)?[ØR□]?\s*\d+(?:[.,]\d+)?(?:\s*°(?:\s*\(\d+°\))?)?$"
)


def parse_dimension_text(raw: str) -> tuple[str, str, str, str] | None:
    """
    Rozloží text kóty na (kind, nominal, tol_upper, tol_lower).
    Vrací None, pokud text nepředstavuje strojírenskou kótu ani technický údaj.
    """
    txt = normalize_cad_ocr_text(raw)
    if not txt:
        return None

    if _RE_GDT_CHARS.search(txt):
        mg = _RE_GDT_PARSE.match(txt)
        if mg:
            sym = (mg.group("sym") or "").strip()
            tol = (mg.group("tol") or "").strip()
            dat = (mg.group("dat") or "").strip()
            nom_label = f"{sym} {tol}".strip() if sym else tol
            return ("gdt", nom_label, dat, "")
        return ("gdt", txt, "", "")

    if _RE_SURFACE.match(txt):
        return ("surface", txt, "", "")

    if _RE_CHAMFER.match(txt):
        return ("chamfer", txt, "", "")

    if _RE_THREAD.match(txt):
        return ("thread", txt, "", "")

    m = _RE_BILATERAL.match(txt)
    if m:
        v = m.group("val").strip()
        return ("dimension", m.group("nom").strip(), f"+{v}", f"-{v}")

    m = _RE_ASYM_SIGNED.match(txt) or _RE_ASYM_SPACED.match(txt)
    if m:
        up = m.group("up").replace(" ", "")
        lo = m.group("lo").replace(" ", "")
        if up != "0" and not up.startswith(("+", "-")):
            up = f"+{up}"
        if lo != "0" and not lo.startswith(("+", "-")):
            lo = f"-{lo}"
        return ("dimension", m.group("nom").strip(), up, lo)

    m = _RE_SINGLE_DEV.match(txt)
    if m:
        dev = m.group("dev").replace(" ", "")
        if dev.startswith("-"):
            return ("dimension", m.group("nom").strip(), "0", dev)
        return ("dimension", m.group("nom").strip(), dev, "0")

    m = _RE_ISO_FIT.match(txt)
    if m:
        return ("dimension", m.group("nom").strip(), m.group("fit").strip(), "")

    if _RE_PLAIN_DIM.match(txt):
        return ("dimension", txt, "", "")

    return None


def _rgb_buffer_to_gray(rgb_bytes: bytes | None, width: int, height: int, bytes_per_line: int) -> np.ndarray | None:
    if rgb_bytes is None or width <= 0 or height <= 0:
        return None
    arr = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape((height, bytes_per_line))[:, : width * 3]
    rgb = arr.reshape((height, width, 3)).astype(np.float32)
    return 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]


def _split_line_occluded_tolerance(span: _RawSpan, gray_img: np.ndarray | None) -> _RawSpan:
    """
    Opraví případ, kdy svislá čára splyne se znaménkem '-' v toleranci ('10 |-0,05')
    a OCR celý shluk spojí do jednoho čísla ('100,05' nebo '101-0,05').
    """
    if span.source != "ocr":
        return span
    t = span.text.strip()
    m = re.match(r"^((?:\d+\s*×\s*)?[ØR□]?\s*\d+?)(?:[|Il1])?([+-]?\s*0[.,]\d+)$", t)
    if not m:
        return span

    nom_part, tol_part = m.group(1), m.group(2).replace(" ", "")
    if tol_part.startswith(("+", "-")) and not re.search(r"\d1$", nom_part):
        return dataclasses.replace(span, text=f"{nom_part} {tol_part}")

    if gray_img is None:
        return span

    h_img, w_img = gray_img.shape
    if span.w < 6 or span.h < 6:
        return span

    ink = ((255.0 - gray_img) > 55.0).astype(np.float32)

    if span.angle_deg < 45:
        xs0 = max(0, int(round(span.x0 + 0.15 * span.w)))
        xs1 = min(w_img, int(round(span.x1 - 0.25 * span.w)))
        if xs1 - xs0 < 3:
            return span
        strips = []
        yt0 = max(0, int(round(span.y0 - 0.70 * span.h)))
        yt1 = max(0, int(round(span.y0 - 2.0)))
        if yt1 - yt0 >= 3:
            strips.append(ink[yt0:yt1, xs0:xs1].mean(axis=0))
        yb0 = min(h_img, int(round(span.y1 + 2.0)))
        yb1 = min(h_img, int(round(span.y1 + 0.70 * span.h)))
        if yb1 - yb0 >= 3:
            strips.append(ink[yb0:yb1, xs0:xs1].mean(axis=0))
    else:
        ys0 = max(0, int(round(span.y0 + 0.25 * span.h)))
        ys1 = min(h_img, int(round(span.y1 - 0.15 * span.h)))
        if ys1 - ys0 < 3:
            return span
        strips = []
        xl0 = max(0, int(round(span.x0 - 0.70 * span.w)))
        xl1 = max(0, int(round(span.x0 - 2.0)))
        if xl1 - xl0 >= 3:
            strips.append(ink[ys0:ys1, xl0:xl1].mean(axis=1))
        xr0 = min(w_img, int(round(span.x1 + 2.0)))
        xr1 = min(w_img, int(round(span.x1 + 0.70 * span.w)))
        if xr1 - xr0 >= 3:
            strips.append(ink[ys0:ys1, xr0:xr1].mean(axis=1))

    if not strips:
        return span

    line_score = np.maximum.reduce(strips) if len(strips) > 1 else strips[0]
    if float(np.max(line_score)) < 0.65:
        return span

    if tol_part.startswith(("+", "-")) and len(nom_part) >= 2 and nom_part.endswith("1"):
        nom_part = nom_part[:-1]
    if not tol_part.startswith(("+", "-")):
        tol_part = f"-{tol_part}"

    return dataclasses.replace(span, text=f"{nom_part} {tol_part}")


def _rect_overlap_metrics(
    r1: tuple[float, float, float, float],
    r2: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Vrací (iou, containment_ratio, area1, area2) pro dva obdélníky (x, y, w, h)."""
    x1, y1, w1, h1 = r1
    x2, y2, w2, h2 = r2
    a1 = max(0.0, w1) * max(0.0, h1)
    a2 = max(0.0, w2) * max(0.0, h2)
    ix0 = max(x1, x2)
    iy0 = max(y1, y2)
    ix1 = min(x1 + w1, x2 + w2)
    iy1 = min(y1 + h1, y2 + h2)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0, 0.0, a1, a2
    inter = (ix1 - ix0) * (iy1 - iy0)
    union = max(a1 + a2 - inter, 1e-6)
    min_a = max(min(a1, a2), 1e-6)
    return inter / union, inter / min_a, a1, a2


def _deduplicate_dimensions(items: list[DetectedDimension]) -> list[DetectedDimension]:
    """
    Odstraní duplicitní detekce téže kóty vzniklé z více průchodů OCR (0° vs. 90°)
    nebo z překryvu dílčího a sloučeného boxu. Upřednostní přesnější/těsnější box.
    """
    if len(items) <= 1:
        return items

    keep = [True] * len(items)
    for i in range(len(items)):
        if not keep[i]:
            continue
        for j in range(i + 1, len(items)):
            if not keep[j]:
                continue
            a, b = items[i], items[j]
            iou, contain, area_a, area_b = _rect_overlap_metrics(a.rect, b.rect)
            same_value = (a.kind, a.nominal, a.tol_upper, a.tol_lower) == (
                b.kind,
                b.nominal,
                b.tol_upper,
                b.tol_lower,
            )

            if same_value and (iou > 0.30 or contain > 0.65):
                score_a = a.confidence - 1e-7 * area_a
                score_b = b.confidence - 1e-7 * area_b
                if score_a >= score_b:
                    keep[j] = False
                else:
                    keep[i] = False
                    break
            elif contain > 0.78:
                rich_a = (a.kind == "gdt", bool(a.tol_upper or a.tol_lower), len(a.nominal), a.confidence)
                rich_b = (b.kind == "gdt", bool(b.tol_upper or b.tol_lower), len(b.nominal), b.confidence)
                if rich_a >= rich_b:
                    keep[j] = False
                else:
                    keep[i] = False
                    break

    filtered = [d for d, k in zip(items, keep) if k]
    return [dataclasses.replace(d, uid=f"det_{idx}") for idx, d in enumerate(filtered)]


def _finalize_spans(spans: list[_RawSpan], gray_img: np.ndarray | None = None) -> list[DetectedDimension]:
    pre_spans = [_split_line_occluded_tolerance(s, gray_img) for s in spans]
    merged = _merge_spans(pre_spans, gray_img=gray_img)
    results: list[DetectedDimension] = []
    for idx, m in enumerate(merged):
        parsed = parse_dimension_text(m.text)
        if parsed is None:
            continue
        kind, nom, up, lo = parsed
        zone = compute_iso_zone(0.5 * (m.nx0 + m.nx1), 0.5 * (m.ny0 + m.ny1))
        pad = 2.0
        results.append(
            DetectedDimension(
                uid=f"det_{idx}",
                rect=(max(0.0, m.x0 - pad), max(0.0, m.y0 - pad), m.w + 2.0 * pad, m.h + 2.0 * pad),
                raw_text=" ".join(m.text.split()),
                kind=kind,
                nominal=nom,
                tol_upper=up,
                tol_lower=lo,
                zone=zone,
                angle_deg=m.angle_deg,
                source=m.source,
                confidence=m.confidence,
            )
        )
    return _deduplicate_dimensions(results)


def detect_from_pdf(
    pdf_bytes: bytes,
    page_index: int,
    dpi: int,
    cw_rotation: int = 0,
    crop_norm: tuple[float, float, float, float] | None = None,
    rgb_bytes: bytes | None = None,
    img_w: int = 0,
    img_h: int = 0,
    bytes_per_line: int = 0,
    filter_border: bool = True,
    filter_titleblock: bool = True,
) -> list[DetectedDimension]:
    """Vektorová extrakce kót a tolerancí z PDF vrstvy + ONNX klasifikace GD&T symbolů."""
    gray_img = _rgb_buffer_to_gray(rgb_bytes, img_w, img_h, bytes_per_line)
    doc = pdfium.PdfDocument(pdf_bytes)
    try:
        page = doc[page_index]
        total_cw = (page.get_rotation() + cw_rotation) % 360
        x0_pt, y0_pt, x1_pt, y1_pt = page.get_bbox()
        w_pt = max(1e-6, x1_pt - x0_pt)
        h_pt = max(1e-6, y1_pt - y0_pt)
        scale = dpi / 72.0

        full_w_px = (h_pt if total_cw in (90, 270) else w_pt) * scale
        full_h_px = (w_pt if total_cw in (90, 270) else h_pt) * scale

        if crop_norm is not None:
            cx_n, cy_n, cw_n, ch_n = crop_norm
        else:
            cx_n, cy_n, cw_n, ch_n = 0.0, 0.0, 1.0, 1.0

        crop_x0_px = cx_n * full_w_px
        crop_y0_px = cy_n * full_h_px
        crop_x1_px = (cx_n + cw_n) * full_w_px
        crop_y1_px = (cy_n + ch_n) * full_h_px

        tp = page.get_textpage()
        raw_spans: list[_RawSpan] = []
        n_rects = tp.count_rects()

        for i in range(n_rects):
            rx0, ry0, rx1, ry1 = tp.get_rect(i)
            txt = tp.get_text_bounded(rx0, ry0, rx1, ry1).strip()
            if not txt:
                continue

            ux0 = (rx0 - x0_pt) / w_pt
            ux1 = (rx1 - x0_pt) / w_pt
            uy0 = 1.0 - (ry1 - y0_pt) / h_pt
            uy1 = 1.0 - (ry0 - y0_pt) / h_pt

            if total_cw == 0:
                nx0, ny0, nx1, ny1 = ux0, uy0, ux1, uy1
            elif total_cw == 90:
                nx0, ny0, nx1, ny1 = 1.0 - uy1, ux0, 1.0 - uy0, ux1
            elif total_cw == 180:
                nx0, ny0, nx1, ny1 = 1.0 - ux1, 1.0 - uy1, 1.0 - ux0, 1.0 - uy0
            else:
                nx0, ny0, nx1, ny1 = uy0, 1.0 - ux1, uy1, 1.0 - ux0

            fx0 = nx0 * full_w_px
            fy0 = ny0 * full_h_px
            fx1 = nx1 * full_w_px
            fy1 = ny1 * full_h_px

            fcx = 0.5 * (fx0 + fx1)
            fcy = 0.5 * (fy0 + fy1)
            if not (crop_x0_px <= fcx <= crop_x1_px and crop_y0_px <= fcy <= crop_y1_px):
                continue

            sx0 = fx0 - crop_x0_px
            sy0 = fy0 - crop_y0_px
            sx1 = fx1 - crop_x0_px
            sy1 = fy1 - crop_y0_px
            ang = 90.0 if ((sy1 - sy0) > (sx1 - sx0) * 1.4 and len(txt) >= 2) else 0.0

            sp = _RawSpan(
                x0=sx0,
                y0=sy0,
                x1=sx1,
                y1=sy1,
                text=txt,
                angle_deg=ang,
                source="vector",
                confidence=1.0,
                nx0=nx0,
                ny0=ny0,
                nx1=nx1,
                ny1=ny1,
            )
            if not _is_boilerplate(sp, filter_border=filter_border, filter_titleblock=filter_titleblock):
                raw_spans.append(sp)

        return _finalize_spans(raw_spans, gray_img=gray_img)
    finally:
        doc.close()


def _box_iou(a: _RawSpan, b: _RawSpan) -> float:
    ix0 = max(a.x0, b.x0)
    iy0 = max(a.y0, b.y0)
    ix1 = min(a.x1, b.x1)
    iy1 = min(a.y1, b.y1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    union = a.w * a.h + b.w * b.h - inter
    return inter / max(union, 1e-6)


def detect_from_raster_rgb(
    rgb_bytes: bytes,
    width: int,
    height: int,
    bytes_per_line: int,
    filter_border: bool = True,
    filter_titleblock: bool = True,
) -> list[DetectedDimension]:
    """Víceúhlová rastrová OCR detekce (0° + 90°) + normalizace OCR + ONNX klasifikace GD&T symbolů."""
    global last_raw_ocr_spans
    last_raw_ocr_spans = []

    ocr = _get_ocr_engine()
    if ocr is None or width <= 0 or height <= 0:
        return []

    arr = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape((height, bytes_per_line))[:, : width * 3]
    img_0 = arr.reshape((height, width, 3))
    gray_img = _rgb_buffer_to_gray(rgb_bytes, width, height, bytes_per_line)

    raw_spans: list[_RawSpan] = []

    res_0, _ = ocr(img_0)
    if res_0:
        for entry in res_0:
            pts, raw_txt, score = entry[0], str(entry[1]).strip(), float(entry[2])
            if not raw_txt:
                continue
            last_raw_ocr_spans.append((raw_txt, score))
            if score < 0.16:
                continue
            txt = normalize_cad_ocr_text(raw_txt)
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            x0, y0, x1, y1 = float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))
            dx = pts[1][0] - pts[0][0]
            dy = pts[1][1] - pts[0][1]
            ang = abs(math.degrees(math.atan2(dy, dx)))
            sp = _RawSpan(
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
                text=txt,
                angle_deg=90.0 if ang > 45.0 else 0.0,
                source="ocr",
                confidence=score,
                nx0=x0 / width,
                ny0=y0 / height,
                nx1=x1 / width,
                ny1=y1 / height,
            )
            if not _is_boilerplate(sp, filter_border=filter_border, filter_titleblock=filter_titleblock):
                raw_spans.append(sp)

    img_90 = np.rot90(img_0, k=-1)
    res_90, _ = ocr(img_90)
    if res_90:
        for entry in res_90:
            pts, raw_txt, score = entry[0], str(entry[1]).strip(), float(entry[2])
            if not raw_txt:
                continue
            last_raw_ocr_spans.append((raw_txt, score))
            if score < 0.16:
                continue
            txt = normalize_cad_ocr_text(raw_txt)
            orig_pts = [(float(p[1]), float(height - p[0])) for p in pts]
            xs = [p[0] for p in orig_pts]
            ys = [p[1] for p in orig_pts]
            x0 = max(0.0, min(xs))
            y0 = max(0.0, min(ys))
            x1 = min(float(width), max(xs))
            y1 = min(float(height), max(ys))
            sp = _RawSpan(
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
                text=txt,
                angle_deg=90.0,
                source="ocr",
                confidence=score,
                nx0=x0 / width,
                ny0=y0 / height,
                nx1=x1 / width,
                ny1=y1 / height,
            )
            if _is_boilerplate(sp, filter_border=filter_border, filter_titleblock=filter_titleblock):
                continue
            if any(_box_iou(sp, existing) > 0.45 for existing in raw_spans):
                continue
            raw_spans.append(sp)

    return _finalize_spans(raw_spans, gray_img=gray_img)
