import base64
import csv
import io

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, Response

import ocr_engine as eng

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024


def b64(img):
    img = img if img.ndim == 2 or img.shape[2] == 3 else img[:, :, :3]
    h, w = img.shape[:2]
    if w > 900:
        img = cv2.resize(img, (900, int(h * 900 / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def read_upload():
    f = request.files.get("image")
    if not f:
        return None, "Tidak ada file gambar."
    data = np.frombuffer(f.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return None, "File bukan gambar yang valid (gunakan JPG/PNG)."
    return img, None


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/ocr")
def api_ocr():
    img, err = read_upload()
    if err:
        return jsonify(error=err), 400
    compare = request.form.get("compare") == "1"
    res = eng.process(img, "usulan")
    out = {
        "usulan": {"text": res["text"], "confidence": res["confidence"], "parsed": res["parsed"],
                   "skew_angle": res["skew_angle"], "processed": b64(res["processed"])},
        "tahapan": {k: b64(v) for k, v in res["stages"].items()},
    }
    if compare:
        base = eng.process(img, "baseline")
        out["baseline"] = {"text": base["text"], "confidence": base["confidence"], "parsed": base["parsed"]}
    return jsonify(out)


@app.post("/api/export")
def api_export():
    data = request.get_json(force=True)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["toko", "tanggal", "nama", "qty", "harga"])
    for it in data.get("items", []):
        w.writerow([data.get("toko", ""), data.get("tanggal", ""), it.get("nama", ""), it.get("qty", 1), it.get("harga", 0)])
    w.writerow([])
    w.writerow(["TOTAL", "", "", "", data.get("total", "")])
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=nota.csv"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
