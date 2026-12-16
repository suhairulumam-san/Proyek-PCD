"""Mesin OCR nota: pra-pemrosesan citra (OpenCV) + Tesseract + parser struktur nota.

Dua mode dipakai untuk eksperimen artikel:
  - baseline : grayscale -> Tesseract
  - usulan   : crop nota -> resize -> koreksi pencahayaan -> denoise -> deskew
               -> binarisasi adaptif -> Tesseract
"""
import re
import cv2
import numpy as np
import pytesseract

TESS_CONFIG = "--oem 1 --psm 6 -l ind+eng"


# ---------------------------------------------------------------- preprocessing
def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def _order_pts(pts):
    pts = pts.reshape(4, 2).astype("float32")
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], "float32")


def crop_receipt(img):
    """Deteksi kertas nota (kontur terang terbesar) -> perspective warp ke persegi panjang.
    Sekaligus meluruskan nota dan membuang latar meja. Jika gagal, kembalikan citra asli."""
    gray = to_gray(img)
    h, w = gray.shape
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((max(9, w // 40),) * 2, np.uint8))
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return img
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 0.25 * h * w or cv2.contourArea(c) > 0.97 * h * w:
        return img  # terlalu kecil (salah deteksi) atau sudah memenuhi frame
    peri = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.02 * peri, True)
    box = approx if len(approx) == 4 else cv2.boxPoints(cv2.minAreaRect(c))
    src = _order_pts(np.asarray(box))
    # masuk sedikit ke dalam (2%) agar tepi gelap tidak ikut
    ctr = src.mean(0)
    src = ctr + (src - ctr) * 0.98
    tl, tr, br, bl = src
    W = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    H = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    if W < 50 or H < 50:
        return img
    if W > H * 1.2:  # nota umumnya tegak; jika terdeteksi melintang, putar
        src = np.roll(src, -1, axis=0)
        W, H = H, W
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], "float32")
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (W, H), flags=cv2.INTER_CUBIC)


def resize_for_ocr(gray, target_w=1000, max_scale=2.0):
    """Skala ke ~target_w, pembesaran dibatasi max_scale agar huruf tidak buram."""
    h, w = gray.shape
    scale = min(target_w / w, max_scale)
    if abs(scale - 1) < 0.05:
        return gray
    interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=interp)


def flatten_illumination(gray):
    """Bagi dengan estimasi latar (background) untuk meratakan bayangan/pencahayaan."""
    k = max(31, (min(gray.shape) // 15) | 1)
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.medianBlur(bg, 21)
    norm = cv2.divide(gray, bg, scale=255)
    return norm


def estimate_skew(binary_inv):
    coords = np.column_stack(np.where(binary_inv > 0))
    if len(coords) < 500:
        return 0.0
    angle = cv2.minAreaRect(coords.astype(np.float32))[-1]
    angle = -(90 + angle) if angle < -45 else -angle
    return float(angle) if abs(angle) < 15 else 0.0


def deskew(gray):
    inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    angle = estimate_skew(inv)
    if abs(angle) < 0.3:
        return gray, 0.0
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    out = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return out, angle


def preprocess(img, denoise=False, binarize=False):
    """Pipeline usulan. Kembalikan (citra_akhir, dict_tahapan, sudut_deskew).
    Hasil ablasi: denoise dan binarisasi adaptif tidak membantu Tesseract, jadi default dimatikan
    (tetap tersedia sebagai opsi untuk eksperimen)."""
    stages = {}
    img = crop_receipt(img)
    stages["1_crop_perspektif"] = img
    g = resize_for_ocr(to_gray(img))
    stages["2_gray_resize"] = g
    g = flatten_illumination(g)
    stages["3_ratakan_cahaya"] = g
    if denoise:
        g = cv2.fastNlMeansDenoising(g, None, h=7, templateWindowSize=7, searchWindowSize=21)
        stages["4_denoise"] = g
    g, angle = deskew(g)
    stages["5_deskew"] = g
    if binarize:
        g = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 41, 15)
        stages["6_binarisasi"] = g
    return g, stages, angle


def baseline_image(img):
    return to_gray(img)


# ---------------------------------------------------------------- OCR
def run_ocr(gray_or_bin):
    return pytesseract.image_to_string(gray_or_bin, config=TESS_CONFIG)


def ocr_with_conf(gray_or_bin):
    d = pytesseract.image_to_data(gray_or_bin, config=TESS_CONFIG, output_type=pytesseract.Output.DICT)
    confs = [float(c) for c, t in zip(d["conf"], d["text"]) if t.strip() and float(c) >= 0]
    return float(np.mean(confs)) if confs else 0.0


# ---------------------------------------------------------------- parser
MONTHS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "mei": 5, "may": 5, "jun": 6, "jul": 7,
          "agu": 8, "aug": 8, "ags": 8, "sep": 9, "okt": 10, "oct": 10, "nov": 11, "des": 12, "dec": 12}

DATE_PATTERNS = [
    re.compile(r"\b(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})\b"),
    re.compile(r"\b(\d{4})[/\-.](\d{1,2})[/\-.](\d{1,2})\b"),
    re.compile(r"\b(\d{1,2})\s+([A-Za-z]{3,9})\s+(\d{2,4})\b"),
]
TOTAL_KEYS = re.compile(r"\b(grand\s*total|total\s*bayar|total\s*belanja|total|jumlah|tagihan|amount\s*due)\b", re.I)
SKIP_KEYS = re.compile(r"\b(subtotal|sub\s*total|tunai|cash|kembali|change|kartu|debit|credit|ppn|pajak|tax|diskon|disc|service)\b", re.I)
AMOUNT = re.compile(r"(?<![\d.,])(\d{1,3}(?:[.,]\d{3})+|\d+)(?:[.,]\d{2})?(?![\d])")


def parse_amount(s):
    """'12.500' / '12,500' / '12.500,00' -> 12500 (format rupiah)."""
    s = s.strip().replace("Rp", "").replace("rp", "").strip()
    s = re.sub(r"[.,]\d{2}$", "", s) if re.search(r"[.,]\d{3}[.,]\d{2}$", s) else s
    digits = re.sub(r"[^\d]", "", s)
    return int(digits) if digits else None


def find_date(text):
    for i, p in enumerate(DATE_PATTERNS):
        m = p.search(text)
        if not m:
            continue
        a, b, c = m.groups()
        try:
            if i == 0:
                d, mo, y = int(a), int(b), int(c)
            elif i == 1:
                y, mo, d = int(a), int(b), int(c)
            else:
                mo = MONTHS.get(b[:3].lower())
                if not mo:
                    continue
                d, y = int(a), int(c)
            if y < 100:
                y += 2000
            if 1 <= d <= 31 and 1 <= mo <= 12 and 2000 <= y <= 2100:
                return f"{y:04d}-{mo:02d}-{d:02d}"
        except ValueError:
            continue
    return None


def last_amount_span(line):
    """(nilai, (start, end)) dari angka harga terakhir di baris, atau (None, None)."""
    ms = [m for m in AMOUNT.finditer(line) if (parse_amount(m.group(0)) or 0) >= 100]
    if not ms:
        return None, None
    m = ms[-1]
    return parse_amount(m.group(0)), m.span()


def last_amount(line):
    return last_amount_span(line)[0]


def parse_receipt(text):
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    merchant = next((l for l in lines[:5] if sum(ch.isalpha() for ch in l) >= 3), None)
    date = find_date(text)

    total = None
    for l in reversed(lines):
        if TOTAL_KEYS.search(l) and not re.search(r"\bsub\s*total\b", l, re.I):
            v = last_amount(l)
            if v:
                total = v
                break

    items = []
    for l in lines:
        if TOTAL_KEYS.search(l) or SKIP_KEYS.search(l):
            continue
        amt, span = last_amount_span(l)
        if amt is None or find_date(l):
            continue
        name = (l[:span[0]] + " " + l[span[1]:]).replace("Rp", " ").replace("rp.", " ")
        name = re.sub(r"[^\w\s/&%.-]", " ", name)
        name = re.sub(r"\s+", " ", name).strip(" .-")
        qty = 1
        m = re.match(r"^(\d{1,2})\s*[xX]\s*(.+)", name)  # "2x Indomie" -> qty 2
        if m:
            qty, name = int(m.group(1)), m.group(2).strip()
        if len(name) < 2:
            continue
        items.append({"nama": name, "qty": qty, "harga": amt})

    if total is None and items:
        total = max(i["harga"] for i in items) if len(items) == 1 else None
    check = sum(i["harga"] for i in items)
    return {
        "toko": merchant,
        "tanggal": date,
        "items": items,
        "total": total,
        "jumlah_item_terbaca": check,
        "total_cocok": (total == check) if total is not None and items else None,
    }


# ---------------------------------------------------------------- API tingkat atas
def process(img, mode="usulan"):
    if mode == "baseline":
        proc, stages, angle = baseline_image(img), {}, 0.0
    else:
        proc, stages, angle = preprocess(img)
    text = run_ocr(proc)
    conf = ocr_with_conf(proc)
    return {"text": text, "confidence": round(conf, 1), "parsed": parse_receipt(text),
            "stages": stages, "skew_angle": round(angle, 2), "processed": proc}
