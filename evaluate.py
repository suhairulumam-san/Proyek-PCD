"""Evaluasi baseline vs usulan. Metrik: CER, WER, akurasi tanggal, akurasi total, waktu.

Pemakaian:  python eval/evaluate.py [folder_samples]
Folder berisi pasangan  X.jpg/png + X.json  (field: teks, tanggal, total).
Keluaran: eval/hasil.csv (per gambar) dan ringkasan di terminal (siap masuk tabel artikel).
"""
import csv
import json
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ocr_engine as eng


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def norm(t):
    # buang baris pemisah (----, ====) agar CER tidak terinflasi karakter dekoratif
    lines = [l for l in t.splitlines() if any(c.isalnum() for c in l)]
    return " ".join(" ".join(lines).split())


def cer(ref, hyp):
    ref, hyp = norm(ref), norm(hyp)
    return edit_distance(ref, hyp) / max(len(ref), 1)


def wer(ref, hyp):
    r, h = norm(ref).split(), norm(hyp).split()
    return edit_distance(r, h) / max(len(r), 1)


MODES = ("baseline", "usulan", "usulan+denoise", "usulan+binarisasi")


def run_mode(img, mode):
    if mode in ("baseline", "usulan"):
        return eng.process(img, mode)
    g, _, _ = eng.preprocess(img, denoise=(mode == "usulan+denoise"), binarize=(mode == "usulan+binarisasi"))
    text = eng.run_ocr(g)
    return {"text": text, "confidence": eng.ocr_with_conf(g), "parsed": eng.parse_receipt(text)}


def main(folder):
    folder = Path(folder)
    rows = []
    for jpath in sorted(folder.glob("*.json")):
        imgp = next((p for p in (jpath.with_suffix(".jpg"), jpath.with_suffix(".png")) if p.exists()), None)
        if not imgp:
            continue
        gt = json.loads(jpath.read_text())
        img = cv2.imread(str(imgp))
        for mode in MODES:
            t0 = time.time()
            r = run_mode(img, mode)
            dt = time.time() - t0
            p = r["parsed"]
            rows.append({"file": imgp.name, "level": gt.get("level_degradasi", ""), "mode": mode,
                         "CER": round(cer(gt["teks"], r["text"]), 4), "WER": round(wer(gt["teks"], r["text"]), 4),
                         "tanggal_benar": int(p["tanggal"] == gt["tanggal"]), "total_benar": int(p["total"] == gt["total"]),
                         "conf": r["confidence"], "detik": round(dt, 2)})
            print(rows[-1])
    out = Path(__file__).parent / "hasil.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    print("\n=== RINGKASAN (rata-rata) ===")
    print(f"{'mode':18} {'CER':>7} {'WER':>7} {'tgl%':>6} {'total%':>7} {'detik':>6}")
    for mode in MODES:
        rs = [r for r in rows if r["mode"] == mode]
        n = len(rs)
        print(f"{mode:18} {sum(r['CER'] for r in rs)/n:7.3f} {sum(r['WER'] for r in rs)/n:7.3f} "
              f"{100*sum(r['tanggal_benar'] for r in rs)/n:6.1f} {100*sum(r['total_benar'] for r in rs)/n:7.1f} "
              f"{sum(r['detik'] for r in rs)/n:6.2f}")
    print(f"\nDetail per gambar: {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "samples")
