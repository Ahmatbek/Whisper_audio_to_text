import os, tempfile, shutil, requests, uuid, subprocess
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
from faster_whisper import WhisperModel

MODEL_NAME    = os.getenv("WHISPER_MODEL", "small")
COMPUTE_TYPE  = os.getenv("WHISPER_COMPUTE", "int8")
VAD           = os.getenv("WHISPER_VAD", "true").lower() == "true"

def ensure_ffmpeg():
    try:
        subprocess.run(["ffmpeg", "-version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    except Exception:
        raise RuntimeError("ffmpeg is not installed. Install it (e.g., `brew install ffmpeg` on macOS).")

ensure_ffmpeg()

model = WhisperModel(MODEL_NAME, compute_type=COMPUTE_TYPE)

app = FastAPI(title="Whisper STT", version="1.0")

@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "compute_type": COMPUTE_TYPE, "vad": VAD}

def _save_upload_to_temp(upload: UploadFile) -> str:
    suffix = "." + (upload.filename.split(".")[-1] if upload.filename and "." in upload.filename else "bin")
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(upload.file, tmp)
        return tmp.name

def _download_to_temp(url: str) -> str:
    r = requests.get(url, stream=True, timeout=30)
    if r.status_code != 200:
        raise HTTPException(400, f"Failed to download: {r.status_code}")
    suffix = "." + (url.split("?")[0].split("#")[0].split(".")[-1] if "." in url else "bin")
    path = os.path.join(tempfile.gettempdir(), f"aud_{uuid.uuid4().hex}{'.' + suffix if suffix else ''}")
    with open(path, "wb") as f:
        shutil.copyfileobj(r.raw, f)
    return path

def _transcribe(path: str, language: str | None):
    segments, info = model.transcribe(
        path,
        language=None if not language or language == "auto" else language,
        vad_filter=VAD
    )
    text = "".join(seg.text for seg in segments).strip()
    return text, info

@app.post("/transcribe")
async def transcribe(
    file: UploadFile | None = File(default=None),
    url: str | None = Form(default=None),
    language: str | None = Form(default="auto")  # e.g., "ru", "en", "tr", "ky", or "auto"
):
    if not file and not url:
        raise HTTPException(400, "Provide either a file or a url")

    tmp = None
    try:
        tmp = _save_upload_to_temp(file) if file else _download_to_temp(url)
        text, info = _transcribe(tmp, language)
        return JSONResponse({
            "text": text,
            "language": info.language,
            "duration": info.duration
        })
    finally:
        if tmp and os.path.exists(tmp):
            os.remove(tmp)
