"""Buat nota sintetis + ground truth untuk uji cepat (BUKAN pengganti dataset nyata).

Hasil: samples/nota_XX.jpg dan samples/nota_XX.json (teks acuan + field).
Degradasi: rotasi, bayangan gradien, noise, blur, latar meja gelap.
"""
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
OUT = Path(__file__).resolve().parent.parent / "samples"
OUT.mkdir(exist_ok=True)

TOKO = ["TOKO BERKAH JAYA", "WARUNG MAKAN SEDERHANA", "MINIMARKET SINAR LAMPUNG", "APOTEK SEHAT SENTOSA", "KEDAI KOPI TEPI BUMI"]
BARANG = [("Indomie Goreng", 3500), ("Aqua 600ml", 4000), ("Gula Pasir 1kg", 16000), ("Minyak Goreng 1L", 18500),
          ("Telur Ayam 1kg", 28000), ("Kopi Sachet", 2500), ("Roti Tawar", 15000), ("Susu UHT 250ml", 7500),
          ("Beras 5kg", 68000), ("Sabun Mandi", 4500), ("Teh Botol", 5000), ("Kecap Manis", 12000)]


def fmt(n):
    return f"{n:,}".replace(",", ".")


def build(seed):
    rnd = random.Random(seed)
    toko = rnd.choice(TOKO)
    d, m, y = rnd.randint(1, 28), rnd.randint(1, 12), rnd.choice([2024, 2025, 2026])
    tgl = f"{d:02d}/{m:02d}/{y}"
    items = []
    for nama, harga in rnd.sample(BARANG, rnd.randint(3, 6)):
        qty = rnd.randint(1, 3)
        items.append((nama, qty, harga * qty))
    total = sum(i[2] for i in items)
    W = 34
    lines = [toko.center(W), "Jl. Soekarno Hatta No. 12".center(W), "Bandar Lampung".center(W), "-" * W, f"Tgl: {tgl}  14:{rnd.randint(10,59)}", "-" * W]
    for nama, qty, sub in items:
        lines.append(f"{qty}x {nama}"[: W - 10].ljust(W - 10) + fmt(sub).rjust(10))
    lines += ["-" * W, "TOTAL".ljust(W - 10) + fmt(total).rjust(10), "TUNAI".ljust(W - 10) + fmt(((total // 50000) + 1) * 50000).rjust(10), "-" * W, "Terima kasih".center(W)]
    gt = {"toko": toko, "tanggal": f"{y:04d}-{m:02d}-{d:02d}", "total": total, "items": [{"nama": n, "qty": q, "harga": s} for n, q, s in items], "teks": "\n".join(lines)}
    return lines, gt, rnd


def render(lines, rnd):
    font = ImageFont.truetype(FONT, 26)
    lh = 36
    w, h = 560, lh * len(lines) + 80
    page = Image.new("L", (w, h), 245)
    dr = ImageDraw.Draw(page)
    for i, l in enumerate(lines):
        dr.text((20, 40 + i * lh), l, font=font, fill=25)
    return np.array(page)


def degrade(gray, rnd, level):
    h, w = gray.shape
    # bayangan gradien
    grad = np.tile(np.linspace(1.0, 1.0 - 0.45 * level, w), (h, 1))
    if rnd.random() < 0.5:
        grad = grad[:, ::-1]
    img = (gray * grad).astype(np.float32)
    img += np.random.default_rng(rnd.randint(0, 9999)).normal(0, 6 + 14 * level, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if level > 0.3:
        img = cv2.GaussianBlur(img, (3, 3), 0.8 + level)
    # tempel di latar meja + rotasi
    canvas = np.full((h + 220, w + 260), 60, np.uint8)
    canvas[110:110 + h, 130:130 + w] = img
    ang = rnd.uniform(-9, 9) * (0.4 + level)
    M = cv2.getRotationMatrix2D((canvas.shape[1] / 2, canvas.shape[0] / 2), ang, 1.0)
    canvas = cv2.warpAffine(canvas, M, (canvas.shape[1], canvas.shape[0]), borderValue=60)
    # turunkan resolusi seperti foto HP jauh
    s = 0.75 - 0.25 * level
    return cv2.resize(canvas, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    for i in range(n):
        lines, gt, rnd = build(i)
        level = (i % 4) / 3  # 0, .33, .67, 1 -> bersih sampai sangat buruk
        gt["level_degradasi"] = round(level, 2)
        img = degrade(render(lines, rnd), rnd, level)
        cv2.imwrite(str(OUT / f"nota_{i:02d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        (OUT / f"nota_{i:02d}.json").write_text(json.dumps(gt, ensure_ascii=False, indent=1))
    print(f"{n} nota dibuat di {OUT}")
