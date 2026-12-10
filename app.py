"""API ringan (TFLite). Jalankan lokal: uvicorn app:app --port 8000"""
import io, json, threading
import numpy as np
from PIL import Image, ImageOps
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from ai_edge_litert.interpreter import Interpreter

IMG = 224
CONF_THRESHOLD = 0.60   # di bawah ini hasil ditandai "kurang pasti"

interpreter = Interpreter(model_path="model.tflite")
interpreter.allocate_tensors()
inp_idx = interpreter.get_input_details()[0]["index"]
out_idx = interpreter.get_output_details()[0]["index"]
classes = json.load(open("class_names.json"))
lock = threading.Lock()

app = FastAPI(title="API Estimasi Umur Memar")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/")
def health():
    return {"status": "ok", "classes": classes}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type not in ("image/jpeg", "image/png"):
        raise HTTPException(400, "Upload file JPG/PNG")
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(await file.read()))).convert("RGB")
        img = ImageOps.fit(img, (IMG, IMG))   # crop tengah jadi persegi (tidak gepeng), seperti foto dataset 640x640
    except Exception:
        raise HTTPException(400, "File gambar tidak valid")
    x = np.expand_dims(np.array(img, dtype="float32"), 0)   # skala 0-255, normalisasi sudah di dalam model
    with lock:
        interpreter.set_tensor(inp_idx, x)
        interpreter.invoke()
        probs = interpreter.get_tensor(out_idx)[0]
    top = int(np.argmax(probs))
    conf = float(probs[top])
    yakin = conf >= CONF_THRESHOLD
    return {
        "prediksi": classes[top],
        "confidence": round(conf, 4),
        "cukup_yakin": yakin,
        "pesan": ("Estimasi umur memar." if yakin else
                  "Hasil kurang pasti (confidence rendah). Mohon andalkan penilaian dokter forensik."),
        "probabilitas": {c: round(float(p), 4) for c, p in zip(classes, probs)},
        "catatan": "Estimasi pendukung, bukan pengganti penilaian dokter forensik.",
    }
