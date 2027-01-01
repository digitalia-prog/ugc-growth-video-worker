import os
import tempfile
import subprocess
import base64
import json
import re
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from openai import OpenAI

app = FastAPI()

# UGC_WORKER_GUARD_V190: authenticate before parsing or processing request bodies.
import asyncio
import hashlib
import hmac
import urllib.request
from fastapi import Request
from fastapi.responses import JSONResponse, Response

_UPLOAD_TICKET_ROUTES = {"/upload-transcribe", "/visual-analyze-upload", "/normalize-capture"}

def _consume_upload_ticket(path: str, ticket: str) -> bool:
    url = os.environ.get("UPSTASH_REDIS_REST_URL", "").rstrip("/")
    token = os.environ.get("UPSTASH_REDIS_REST_TOKEN", "")
    if not url.startswith("https://") or not token:
        raise RuntimeError("Ticket storage unavailable")
    digest = hashlib.sha256(ticket.encode("ascii")).hexdigest()
    key = "ugc:worker:ticket:v190:" + path + ":" + digest
    # DEL is atomic: exactly one request can consume an issued ticket.
    req = urllib.request.Request(url, data=json.dumps(["DEL", key]).encode("utf-8"),
        headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=10) as response:
        data = json.load(response)
    if "error" in data or "result" not in data:
        raise RuntimeError("Ticket storage unavailable")
    return data["result"] == 1

@app.middleware("http")
async def ugc_worker_guard(request: Request, call_next):
    path = request.url.path
    if request.method == "OPTIONS" or (request.method == "GET" and path == "/"):
        return await call_next(request)
    secret = os.environ.get("UGC_WORKER_SECRET", "")
    if len(secret) < 64:
        return JSONResponse({"detail": "Worker protection unavailable"}, status_code=503)
    supplied = request.headers.get("X-UGC-Worker-Secret", "")
    if supplied and hmac.compare_digest(supplied.encode("utf-8"), secret.encode("utf-8")):
        return await call_next(request)
    ticket = request.headers.get("X-UGC-Upload-Ticket", "")
    if request.method == "POST" and path in _UPLOAD_TICKET_ROUTES and re.fullmatch(r"[0-9a-f]{64}", ticket):
        try:
            allowed = await asyncio.to_thread(_consume_upload_ticket, path, ticket)
        except Exception:
            return JSONResponse({"detail": "Upload authorization unavailable"}, status_code=503)
        if allowed:
            return await call_next(request)
    return JSONResponse({"detail": "Worker authorization required"}, status_code=401)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-UGC-Duration", "X-UGC-Audio-Peak"],
)

api_key = os.getenv("OPENAI_API_KEY", "").strip()
if not api_key:
    raise RuntimeError("OPENAI_API_KEY manquante sur Railway")

client = OpenAI(api_key=api_key)

UPLOAD_CHUNK_BYTES = 1024 * 1024
# Garde une marge sous la limite Whisper de 25 MiB.
MAX_TRANSCRIPTION_BYTES = 24 * 1024 * 1024


async def save_upload(upload: UploadFile, destination: Path):
    with destination.open("wb") as output:
        while True:
            chunk = await upload.read(UPLOAD_CHUNK_BYTES)
            if not chunk:
                break
            output.write(chunk)


def extract_audio_for_transcription(input_path: Path, tmpdir: str) -> Path:
    output_path = Path(tmpdir) / "transcription-audio.mp3"

    def encode(bitrate: str):
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(input_path),
                "-map",
                "0:a:0",
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-b:a",
                bitrate,
                str(output_path),
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=300,
        )

    try:
        encode("48k")
        if output_path.stat().st_size > MAX_TRANSCRIPTION_BYTES:
            encode("24k")
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=504, detail="Audio extraction timeout")
    except subprocess.CalledProcessError as exc:
        details = (exc.stderr or "unknown ffmpeg error")[-1200:]
        raise HTTPException(
            status_code=422,
            detail=f"Audio extraction failed: {details}",
        )

    if not output_path.exists() or output_path.stat().st_size == 0:
        raise HTTPException(status_code=422, detail="Aucune piste audio exploitable")

    if output_path.stat().st_size > MAX_TRANSCRIPTION_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Audio trop long apres compression pour une transcription unique",
        )

    return output_path


def transcribe_uploaded_media_with_segments(input_path: Path, tmpdir: str, api_client=None) -> dict:
    """Obtain genuinely timestamped Whisper segments; preserve old transcript contract."""
    audio_path = extract_audio_for_transcription(input_path, tmpdir)
    with audio_path.open("rb") as audio_file:
        result = (api_client or client).audio.transcriptions.create(
            model="whisper-1",
            file=audio_file,
            response_format="verbose_json",
            timestamp_granularities=["segment"],
        )
    segments = []
    for part in (getattr(result, "segments", None) or [])[:300]:
        def field(name, fallback=None):
            return part.get(name, fallback) if isinstance(part, dict) else getattr(part, name, fallback)
        try:
            start = float(field("start", -1))
            end = float(field("end", -1))
        except (ValueError, TypeError):
            continue
        content = str(field("text", "") or "").strip()
        if 0 <= start <= end and content:
            segments.append({"start": round(start, 2), "end": round(end, 2), "text": content[:600]})
    return {"transcript": getattr(result, "text", "") or "", "transcriptSegments": segments}


def transcribe_uploaded_media(input_path: Path, tmpdir: str) -> str:
    audio_path = extract_audio_for_transcription(input_path, tmpdir)

    with audio_path.open("rb") as audio_file:
        transcription = client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file,
        )

    return transcription.text or ""


class VideoRequest(BaseModel):
    url: str
    includeSegments: bool = False


class VisualAnalysisRequest(BaseModel):
    url: str
    transcript: str = ""
    language: str = "French"
    context: dict = Field(default_factory=dict)


MAX_VISUAL_SECONDS = 180.0
MAX_VISUAL_FRAMES = 10


def _format_timecode(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    minutes = int(seconds // 60)
    secs = seconds - (minutes * 60)
    return f"{minutes:02d}:{secs:05.2f}"


def _download_video_for_visuals(url: str, tmpdir: str) -> Path:
    output_template = str(Path(tmpdir) / "visual-source.%(ext)s")
    command = [
        "yt-dlp",
        "--no-playlist",
        "-f",
        "best[height<=720]/best",
        "-o",
        output_template,
        url,
    ]

    try:
        subprocess.run(
            command,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=180,
        )
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=504, detail="Téléchargement vidéo trop long")
    except subprocess.CalledProcessError as exc:
        details = (exc.stderr or "yt-dlp error")[-1200:]
        raise HTTPException(
            status_code=422,
            detail=f"Vidéo inaccessible pour l’analyse visuelle: {details}",
        )

    candidates = sorted(Path(tmpdir).glob("visual-source.*"))
    candidates = [p for p in candidates if p.is_file() and p.stat().st_size > 0]
    if not candidates:
        raise HTTPException(
            status_code=422,
            detail="Aucun fichier vidéo exploitable pour l’analyse visuelle",
        )
    return candidates[0]


def _probe_duration(video_path: Path) -> float:
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(video_path),
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30,
        )
        return max(0.0, float((result.stdout or "0").strip() or 0))
    except Exception:
        return 0.0


def _detect_scene_timestamps(video_path: Path, duration: float) -> list[float]:
    # VISUAL_ENGINE_V12_COVERAGE
    scan_limit = min(duration or MAX_VISUAL_SECONDS, MAX_VISUAL_SECONDS)
    command = [
        "ffmpeg",
        "-hide_banner",
        "-t",
        f"{scan_limit:.3f}",
        "-i",
        str(video_path),
        "-vf",
        "select='gt(scene,0.30)',showinfo",
        "-vsync",
        "vfr",
        "-f",
        "null",
        "-",
    ]

    try:
        result = subprocess.run(
            command,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=180,
        )
        scene_times = [
            float(value)
            for value in re.findall(r"pts_time:([0-9]+(?:\.[0-9]+)?)", result.stderr or "")
        ]
    except Exception:
        scene_times = []

    end = scan_limit if scan_limit > 0 else 30.0
    if end <= 0.3:
        return [max(0.0, end / 2)]

    # VISUAL_ENGINE_V13_RELIABILITY
    # Viser environ une capture toutes les 4 secondes sur les vidéos courtes,
    # tout en respectant la limite globale de frames.
    regular_count = min(
        MAX_VISUAL_FRAMES,
        max(5, int(end / 4.0) + 2),
    )

    if regular_count <= 1:
        anchors = [0.2]
    else:
        usable_end = max(0.2, end - 0.1)
        span = max(0.0, usable_end - 0.2)
        anchors = [
            0.2 + (span * index / (regular_count - 1))
            for index in range(regular_count)
        ]

    snap_window = max(1.5, min(5.0, end / max(regular_count * 3, 1)))
    selected = []
    for index, anchor in enumerate(anchors):
        chosen = anchor
        if 0 < index < len(anchors) - 1 and scene_times:
            nearby = [
                value
                for value in scene_times
                if 0.2 <= value <= end and abs(value - anchor) <= snap_window
            ]
            if nearby:
                chosen = min(nearby, key=lambda value: abs(value - anchor))
        selected.append(max(0.2, min(end - 0.1, chosen)))

    for value in scene_times:
        if len(selected) >= MAX_VISUAL_FRAMES:
            break
        if not (0.2 <= value <= end):
            continue
        if all(abs(value - existing) >= 1.25 for existing in selected):
            selected.append(value)

    deduped = []
    for value in sorted(selected):
        if not deduped or abs(value - deduped[-1]) >= 0.65:
            deduped.append(value)

    if len(deduped) > MAX_VISUAL_FRAMES:
        indexes = [
            round(i * (len(deduped) - 1) / (MAX_VISUAL_FRAMES - 1))
            for i in range(MAX_VISUAL_FRAMES)
        ]
        deduped = [deduped[i] for i in indexes]

    return deduped[:MAX_VISUAL_FRAMES]


def _extract_frame_data_url(video_path: Path, timestamp: float, output_path: Path) -> str:
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-ss",
                f"{timestamp:.3f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-vf",
                "scale=720:-2:force_original_aspect_ratio=decrease",
                "-q:v",
                "5",
                str(output_path),
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=45,
        )
    except Exception:
        return ""

    if not output_path.exists() or output_path.stat().st_size == 0:
        return ""
    encoded = base64.b64encode(output_path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _library_thumbnail(sample_path: Path) -> str:
    """Optional small JPEG from an existing decoded frame; no new model call."""
    for size, quality in ((352, 7), (256, 11)):
        try:
            jpeg = subprocess.run(
                ["ffmpeg", "-v", "error", "-nostdin", "-i", str(sample_path),
                 "-vf", f"scale={size}:{size}:force_original_aspect_ratio=decrease:force_divisible_by=2",
                 "-frames:v", "1", "-c:v", "mjpeg", "-q:v", str(quality),
                 "-threads", "1", "-f", "image2pipe", "pipe:1"],
                check=True, capture_output=True, timeout=3,
            ).stdout
            if jpeg.startswith(b"\xff\xd8") and jpeg.endswith(b"\xff\xd9"):
                image = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
                if len(image) <= 48000:
                    return image
        except Exception:
            pass
    return ""


# VIDEO_INTELLIGENCE_V16 — technical signal is NOT a platform performance metric.
V16_TECHNICAL_LIMIT_SECONDS = 180
V16_FRAME_WIDTH = 48
V16_FRAME_HEIGHT = 27


def _technical_video_intelligence(video_path: Path, duration: float) -> dict:
    """Measure pixel changes on grayscale frames sampled at 1 Hz; no ML inference."""
    info = {"version": "1.6", "samplingHz": 1, "samples": [], "coverageSeconds": 0,
            "durationSeconds": round(duration, 2), "videoWidth": None, "videoHeight": None,
            "frameRate": None, "hasAudio": None, "meanChangePercent": None,
            "limitations": ["Variation visuelle mesurée sur des images à 1 Hz, sans interprétation sémantique par seconde.",
                            "Les scores ne représentent ni l'attention ni la rétention des spectateurs."]}
    try:
        probe = subprocess.run([
            "ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height,avg_frame_rate",
            "-of", "json", str(video_path),
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=30, text=True)
        streams = json.loads(probe.stdout).get("streams", [])
        video_stream = next((s for s in streams if s.get("codec_type") == "video"), {})
        info["videoWidth"] = int(video_stream.get("width") or 0) or None
        info["videoHeight"] = int(video_stream.get("height") or 0) or None
        info["hasAudio"] = any(s.get("codec_type") == "audio" for s in streams)
        rate = str(video_stream.get("avg_frame_rate") or "")
        if "/" in rate:
            num, den = rate.split("/", 1)
            fps = float(num) / float(den) if float(den) else 0
        else:
            fps = float(rate) if rate else 0
        info["frameRate"] = round(fps, 2) if 0 < fps < 1000 else None
    except (ValueError, TypeError, subprocess.SubprocessError, OSError, KeyError):
        info["limitations"].append("Certaines métadonnées vidéo sont indisponibles.")

    coverage = min(max(0, duration), V16_TECHNICAL_LIMIT_SECONDS)
    if coverage <= 0:
        info["limitations"].append("Durée de la vidéo non déterminée.")
        return info
    if duration > V16_TECHNICAL_LIMIT_SECONDS:
        info["limitations"].append("Mesures techniques limitées aux 180 premières secondes de la vidéo.")

    try:
        process = subprocess.run([
            "ffmpeg", "-v", "error", "-t", str(coverage), "-i", str(video_path),
            "-an", "-vf", f"fps=1,scale={V16_FRAME_WIDTH}:{V16_FRAME_HEIGHT},format=gray",
            "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1",
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=120)
        raw = process.stdout
        frame_bytes = V16_FRAME_WIDTH * V16_FRAME_HEIGHT
        count = min(len(raw) // frame_bytes, V16_TECHNICAL_LIMIT_SECONDS)
        previous = None
        changes = []
        for i in range(count):
            current = raw[i * frame_bytes: (i+1) * frame_bytes]
            change = round(100 * sum(abs(a-b) for a, b in zip(current, previous)) /
                           (255 * frame_bytes), 2) if previous is not None else None
            info["samples"].append({"second": i, "changePercent": change})
            if change is not None:
                changes.append(change)
            previous = current
        info["coverageSeconds"] = count
        if changes:
            info["meanChangePercent"] = round(sum(changes)/len(changes), 2)
    except (subprocess.SubprocessError, OSError) as exc:
        info["limitations"].append("Mesure par seconde indisponible : extraction FFmpeg impossible.")
    return info


def _normalize_visual_result(
    parsed: dict,
    frames: list[dict],
    duration: float,
    transcript: str,
) -> dict:
    valid_frames = {index + 1: frame for index, frame in enumerate(frames)}
    transcript_available = bool((transcript or "").strip())

    timeline = []
    for raw in parsed.get("visualTimeline", []) if isinstance(parsed, dict) else []:
        if not isinstance(raw, dict):
            continue
        try:
            frame_index = int(raw.get("frameIndex"))
        except Exception:
            continue

        frame = valid_frames.get(frame_index)
        if not frame:
            continue

        assessment = raw.get("assessment")
        if assessment not in {"strong", "medium", "weak", "neutral", "unknown"}:
            assessment = "unknown"

        # No retention or attention measurement is received from the ad platform.
        risk = "unknown"

        observation = str(raw.get("observation") or "").strip()
        if not observation:
            observation = "Observation non déterminable"
            assessment = "unknown"
            risk = "unknown"

        timeline.append(
            {
                "frameIndex": frame_index,
                "timestampSeconds": frame["timestampSeconds"],
                "timecode": frame["timecode"],
                "label": str(raw.get("label") or "Moment analysé"),
                "observation": observation,
                "assessment": assessment,
                "attentionRisk": risk,
                "evidence": "observed",
            }
        )

    cta = parsed.get("ctaAnalysis") if isinstance(parsed, dict) else {}
    if not isinstance(cta, dict):
        cta = {}

    try:
        cta_frame = int(cta.get("frameIndex")) if cta.get("frameIndex") is not None else None
    except Exception:
        cta_frame = None

    cta_anchor = valid_frames.get(cta_frame) if cta_frame else None

    cta_source = cta.get("evidenceSource")
    if cta_source not in {"visual", "audio", "imported", "none"}:
        cta_source = "none"

    cta_status = cta.get("status")
    if cta_status not in {"explicit", "implicit", "absent", "unknown"}:
        cta_status = "unknown"

    cta_explanation = str(cta.get("explanation") or "").strip()

    if cta_status == "absent":
        cta_status = "unknown"
        cta_source = "none"
        cta_frame = None
        cta_anchor = None
        if transcript_available:
            cta_explanation = (
                "Aucun CTA n’a été observé dans les captures analysées ni identifié "
                "dans la transcription. Son absence visuelle sur l’intégralité de la "
                "vidéo ne peut pas être prouvée à partir de captures échantillonnées."
            )
        else:
            cta_explanation = (
                "Aucun CTA visuel n’a été observé dans les captures analysées. "
                "Le CTA audio n’est pas vérifiable sans transcription, et l’absence "
                "visuelle sur l’intégralité de la vidéo ne peut pas être prouvée."
            )

    if cta_source == "audio" and not transcript_available:
        cta_status = "unknown"
        cta_source = "none"
        cta_frame = None
        cta_anchor = None
        cta_explanation = (
            "Le CTA audio n’est pas vérifiable car aucune transcription n’a été fournie."
        )

    priority_fixes = []
    for raw in parsed.get("priorityFixes", []) if isinstance(parsed, dict) else []:
        if not isinstance(raw, dict) or len(priority_fixes) >= 3:
            continue
        diagnosis = str(raw.get("diagnosis") or "").strip()
        evidence = str(raw.get("evidence") or "").strip()
        action = str(raw.get("action") or "").strip()
        test = str(raw.get("test") or "").strip()
        if not diagnosis or not evidence or not action:
            continue
        priority_fixes.append(
            {
                "priority": len(priority_fixes) + 1,
                "diagnosis": diagnosis,
                "evidence": evidence,
                "action": action,
                "test": test,
            }
        )

    def safe_object(name):
        value = parsed.get(name) if isinstance(parsed, dict) else {}
        return value if isinstance(value, dict) else {}

    proof = safe_object("proofAnalysis")
    proof_status = proof.get("status")
    if proof_status not in {"observed", "not_observed", "unknown"}:
        proof_status = "unknown"

    # Des captures échantillonnées ne peuvent pas prouver l'absence de preuve
    # sur l'intégralité d'une vidéo.
    if proof_status == "not_observed":
        proof_status = "unknown"
        proof = {
            "status": "unknown",
            "observation": (
                "Aucune preuve n’a été observée dans les captures analysées. "
                "Ces captures étant échantillonnées, l’absence de preuve sur "
                "l’intégralité de la vidéo ne peut pas être confirmée."
            ),
            "evidenceSource": "visual",
        }
    else:
        proof = dict(proof)
        proof["status"] = proof_status

    # Si le modèle renvoie CTA inconnu sur la seule base des captures sans
    # CTA concret, ne pas présenter 'visual' comme une preuve de CTA.
    if (
        cta_status == "unknown"
        and cta_source == "visual"
        and not str(cta.get("text") or "").strip()
        and not cta_anchor
    ):
        cta_source = "none"
        if not cta_explanation:
            cta_explanation = (
                "Aucun CTA n’a été observé dans les captures analysées. "
                "Son statut reste inconnu sur l’intégralité de la vidéo."
            )

    # Filtrer les recommandations qui contredisent le niveau de preuve.
    filtered_priority_fixes = []
    cta_terms = (
        "cta",
        "appel à l’action",
        "appel a l'action",
        "appel à l'action",
        "call to action",
    )
    proof_terms = (
        "preuve",
        "proof",
        "témoignage",
        "temoignage",
        "démonstration",
        "demonstration",
    )

    for fix in priority_fixes:
        haystack = " ".join(
            [
                fix.get("diagnosis", ""),
                fix.get("evidence", ""),
                fix.get("action", ""),
            ]
        ).casefold()

        if any(term.casefold() in haystack for term in cta_terms) and (cta_status == "unknown" or cta_source != "visual") and any(term in haystack for term in ("absence", "absent", "aucun", "manque", "missing", "no cta", "not visible")):
            continue

        if cta_status == "unknown" and any(term.casefold() in haystack for term in cta_terms):
            continue

        if proof_status == "unknown" and any(term.casefold() in haystack for term in proof_terms):
            continue

        fix = dict(fix)
        fix["priority"] = len(filtered_priority_fixes) + 1
        filtered_priority_fixes.append(fix)
        if len(filtered_priority_fixes) >= 3:
            break

    priority_fixes = filtered_priority_fixes

    on_screen_text = []
    if isinstance(parsed, dict) and isinstance(parsed.get("onScreenText"), list):
        seen = set()
        for item in parsed.get("onScreenText", []):
            if not isinstance(item, str):
                continue
            value = item.strip()
            if not value:
                continue
            key = value.casefold()
            if key in seen:
                continue
            seen.add(key)
            on_screen_text.append(value)
            if len(on_screen_text) >= 12:
                break

    limitations = [
        "L’analyse visuelle repose sur des captures horodatées échantillonnées et non sur chaque image de la vidéo."
    ]
    if not transcript_available:
        limitations.append(
            "Aucune transcription n’a été fournie : les affirmations audio, verbales et le CTA audio restent non vérifiables."
        )

    return {
        "visualAnalysisAvailable": True,
        "visualAnalysisNote": (
            "Analyse basée sur des captures réelles horodatées et réparties sur la vidéo. "
            "Aucun risque de décrochage ni niveau d’attention n’est estimé."
        ),
        "durationSeconds": round(duration, 2),
        "frameCount": len(frames),
        "visualTimeline": timeline,
        "visualHook": safe_object("visualHook"),
        "pacing": safe_object("pacing"),
        "proofAnalysis": proof,
        "ctaAnalysis": {
            "status": cta_status,
            "text": str(cta.get("text") or "") if cta_status in {"explicit", "implicit"} else "",
            "frameIndex": cta_frame if cta_anchor else None,
            "timestampSeconds": cta_anchor["timestampSeconds"] if cta_anchor else None,
            "timecode": cta_anchor["timecode"] if cta_anchor else "",
            "evidenceSource": cta_source,
            "explanation": cta_explanation,
        },
        "onScreenText": on_screen_text,
        "priorityFixes": priority_fixes,
        "dataIntegrity": {
            "observed": [
                "Images réelles extraites de la vidéo avec horodatages",
            ],
            "estimated": [],
            "imported": [
                "Métadonnées de contexte fournies à l’analyse, lorsqu’elles existent"
            ],
            "limitations": limitations,
            "unavailableMetrics": [
                "CTR réel",
                "ROAS réel",
                "Taux de conversion réel",
                "Courbe de rétention plateforme réelle",
            ],
        },
    }


def _analyze_visual_frames(
    frames: list[dict],
    transcript: str,
    language: str,
    context: dict,
    duration: float,
) -> dict:
    transcript_available = bool((transcript or "").strip())
    frame_legend = "\n".join(
        f"FRAME {index + 1}: {frame['timecode']} ({frame['timestampSeconds']:.2f}s)"
        for index, frame in enumerate(frames)
    )

    prompt = f"""
You are a senior creative strategist specialized in UGC and performance creative.
Return the full JSON analysis in {language}.

You are given REAL timestamped frames sampled across one video, plus a transcript when available and imported metadata.

STRICT EVIDENCE POLICY:
- Never invent a CTA, product, person, on-screen text, proof, shot change, metric, performance result or platform data.
- A visual claim must be supported by one of the supplied frames.
- An audio/verbal claim must be supported by the transcript.
- TRANSCRIPT AVAILABLE: {"yes" if transcript_available else "no"}.
- If TRANSCRIPT AVAILABLE is no, every audio/verbal conclusion must remain unknown. Never say that something is absent from the audio.
- Imported metadata is not visual evidence. If a CTA exists only in metadata, label evidenceSource as "imported".
- The frames are SAMPLES, not every frame in the video. Therefore, if a CTA is not visible in the supplied frames, do NOT conclude it is absent from the entire video. Use status "unknown".
- You do NOT have CTR, ROAS, conversion rate or a real platform retention curve. Never invent them.
- attentionRisk MUST be "unknown". Do not estimate attention, retention, conversion or audience response. Describe observable composition, spoken words, readable text and supplied frames only.
- Do not invent confidence percentages.
- For visualTimeline, use ONLY frameIndex values listed below. Do not create timecodes yourself.
- Do not use "medium" as a default. Use strong/medium/weak only when the visible evidence clearly supports it; otherwise use "unknown".
- No hypotheses, predictions or presumed psychological reactions. A recommendation is a proposed change, never a prediction. Describe the visible hook in terms of actual text and image composition, not impact. Do not claim the whole video lacks a CTA or proof from a few frames. An imported CTA is not a visual CTA. If proposing a different CTA placement, describe it as a variant and not as a verified defect. Preserve original readable text.
- If readable on-screen text appears in any supplied frame, copy the readable text into onScreenText. Do not mention readable on-screen text elsewhere while leaving onScreenText empty.
- Never infer exact wording that is not legible. Preserve spelling as actually visible when readable.
- Give at most 3 priority fixes. Every fix must cite concrete evidence from a frame, transcript, or imported metadata.
- Do not recommend fixing a CTA merely because no CTA was observed in sampled frames. A CTA correction is allowed only when a real CTA problem is evidenced by a visible CTA, transcript, or imported metadata.
- Do not recommend adding proof merely because proof was not observed in sampled frames. Use unknown when the sampled evidence is insufficient.

FRAME LEGEND:
{frame_legend}

REAL TRANSCRIPT:
<<<TRANSCRIPT>>>
{transcript if transcript_available else "[NO TRANSCRIPT PROVIDED]"}
<<<END TRANSCRIPT>>>

IMPORTED METADATA:
{json.dumps(context, ensure_ascii=False)}

Return valid JSON only with this exact shape:
{{
  "visualTimeline": [
    {{
      "frameIndex": 1,
      "label": "",
      "observation": "",
      "assessment": "strong|medium|weak|neutral|unknown",
      "attentionRisk": "unknown"
    }}
  ],
  "visualHook": {{
    "observation": "",
    "assessment": "strong|medium|weak|neutral|unknown",
    "evidence": "what in the supplied frames/transcript supports this"
  }},
  "pacing": {{
    "observation": "",
    "assessment": "strong|medium|weak|neutral|unknown",
    "evidence": ""
  }},
  "proofAnalysis": {{
    "status": "observed|not_observed|unknown",
    "observation": "",
    "evidenceSource": "visual|audio|imported|none"
  }},
  "ctaAnalysis": {{
    "status": "explicit|implicit|absent|unknown",
    "text": "",
    "frameIndex": null,
    "evidenceSource": "visual|audio|imported|none",
    "explanation": ""
  }},
  "onScreenText": [],
  "priorityFixes": [
    {{
      "diagnosis": "",
      "evidence": "",
      "action": "",
      "test": ""
    }}
  ]
}}
"""

    content = [{"type": "text", "text": prompt}]
    for index, frame in enumerate(frames):
        content.append(
            {
                "type": "text",
                "text": f"FRAME {index + 1} — {frame['timecode']}",
            }
        )
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": frame["dataUrl"], "detail": "high"},
            }
        )

    completion = client.chat.completions.create(
        model=os.getenv("OPENAI_VISION_MODEL") or os.getenv("OPENAI_ANALYSIS_MODEL", "gpt-4.1-mini"),
        temperature=0.1,
        messages=[
            {
                "role": "system",
                "content": (
                    "Evidence-first creative analysis. Never fabricate observations, "
                    "absence claims, audio claims or performance metrics. Return valid JSON only."
                ),
            },
            {"role": "user", "content": content},
        ],
    )

    raw = completion.choices[0].message.content or "{}"
    raw = raw.strip().replace("```json", "").replace("```", "").strip()
    try:
        parsed = json.loads(raw)
    except Exception:
        parsed = {}

    return _normalize_visual_result(parsed, frames, duration, transcript)


def _run_visual_analysis_from_path(
    video_path: Path,
    tmpdir: str,
    transcript: str,
    language: str,
    context: dict,
) -> dict:
    duration = _probe_duration(video_path)
    timestamps = _detect_scene_timestamps(video_path, duration)

    frames = []
    sample_paths = []
    frame_dir = Path(tmpdir) / "visual-frames"
    frame_dir.mkdir(exist_ok=True)
    for index, timestamp in enumerate(timestamps, start=1):
        frame_path = frame_dir / f"frame-{index:02d}.jpg"
        data_url = _extract_frame_data_url(video_path, timestamp, frame_path)
        if not data_url:
            continue
        sample_paths.append((timestamp, frame_path))
        frames.append(
            {
                "timestampSeconds": round(timestamp, 3),
                "timecode": _format_timecode(timestamp),
                "dataUrl": data_url,
            }
        )

    if not frames:
        raise HTTPException(
            status_code=422,
            detail="Aucune image exploitable n’a pu être extraite de la vidéo",
        )

    result = _analyze_visual_frames(
        frames=frames,
        transcript=transcript or "",
        language=language or "French",
        context=context or {},
        duration=duration,
    )
    # Independent FFmpeg metadata and 1 Hz variation measurements.
    # Visual semantics still come ONLY from the timestamped AI frame samples.
    result["videoIntelligenceV16"] = _technical_video_intelligence(video_path, duration)
    # Reuse an actual decoded sample near the opening; never block the report.
    thumbnail = _library_thumbnail(min(sample_paths, key=lambda sample: abs(sample[0] - 1.0))[1])
    if thumbnail:
        result["libraryThumbnail"] = thumbnail
    return result



# UGC_INSTAGRAM_SAME_ASSET_V190
# The public post identity, decoded file, transcript and optional progressive URL
# are tied to the same yt-dlp selection. No cookies, proxy or authentication bypass.
def _ig_post_code(raw):
    try:
        u=urlparse(str(raw or ""))
        if u.scheme!="https" or u.hostname not in {"instagram.com","www.instagram.com","m.instagram.com"} or u.username or u.password or u.port not in (None,443): return ""
        m=re.fullmatch(r"/(?:p|reel|tv)/([A-Za-z0-9_-]{5,40})/?",u.path)
        return m.group(1) if m else ""
    except (ValueError,TypeError): return ""

def _ig_media_info_matches(info, code):
    return isinstance(info,dict) and bool(code) and not info.get("entries") and (
        _ig_post_code(info.get("webpage_url")) == code or
        (str(info.get("extractor_key", "")).lower()=="instagram" and str(info.get("display_id", ""))==code))

def _ig_progressive_url(info):
    # Never substitute a thumbnail, page URL, separate video stream or manifest.
    if info.get("requested_formats") or info.get("protocol") not in ("https","http") or info.get("ext")!="mp4": return ""
    if info.get("vcodec") in (None,"none") or info.get("acodec") in (None,"none"): return ""
    try:
        raw=info.get("url") or ""; u=urlparse(raw); host=(u.hostname or "").lower()
        allowed=any(host==x or host.endswith("."+x) for x in ("cdninstagram.com","fbcdn.net"))
        if u.scheme=="https" and allowed and not u.username and not u.password and u.port in (None,443) and len(raw)<=8192: return raw
    except (ValueError,TypeError): pass
    return ""

def _ig_post_metadata(info):
    author=""
    for value in (info.get("uploader_id"),info.get("uploader"),info.get("channel_id")):
        value=str(value or "").lstrip("@")
        if re.fullmatch(r"[A-Za-z0-9._]{1,30}",value) and not value.isdigit() and value.lower() not in {"instagram","profile","profil","unknown"}:
            author=value; break
    caption=info.get("description")
    return {"advertiserName":author,"adText":caption.strip()[:8000] if isinstance(caption,str) else ""}

def _ig_download_post(url, tmpdir):
    code=_ig_post_code(url)
    if not code: raise HTTPException(status_code=422,detail="Ouvrez une publication Instagram précise, pas le profil.")
    command=["yt-dlp","--no-playlist","--write-info-json","--max-filesize","100M","--socket-timeout","20","--retries","1","--merge-output-format","mp4","-f",
        "best[height<=720][ext=mp4][acodec!=none]/best[ext=mp4][acodec!=none]/bestvideo[height<=720]+bestaudio/bestvideo+bestaudio/best[height<=720]/best",
        "-o",str(Path(tmpdir)/"ig-source.%(ext)s"),"--",url]
    try:
        subprocess.run(command,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=140)
    except subprocess.TimeoutExpired: raise HTTPException(status_code=504,detail="Téléchargement Instagram trop long")
    except subprocess.CalledProcessError: raise HTTPException(status_code=422,detail="Média Instagram inaccessible")
    files=[p for p in Path(tmpdir).glob("ig-source.*") if p.is_file() and p.suffix.lower() in {".mp4",".webm",".mkv",".mov",".m4v"} and 0<p.stat().st_size<=100*1024*1024]
    info_files=list(Path(tmpdir).glob("ig-source*.info.json"))
    if len(files)!=1 or len(info_files)!=1: raise HTTPException(status_code=422,detail="Média unique de la publication non confirmé")
    try: info=json.loads(info_files[0].read_text())
    except (ValueError,OSError): raise HTTPException(status_code=422,detail="Identité de la publication non confirmée")
    if not _ig_media_info_matches(info,code): raise HTTPException(status_code=422,detail="Identité du média Instagram non confirmée")
    return files[0],info

def _ig_analyze_same_asset(payload, tmpdir):
    path,info=_ig_download_post(payload.url,tmpdir)
    transcript=""; segments=[]; audio_status="unavailable"
    try:
        probe=subprocess.run(["ffprobe","-v","error","-select_streams","a","-show_entries","stream=index","-of","json",str(path)],check=True,capture_output=True,text=True,timeout=15)
        has_audio=bool(json.loads(probe.stdout).get("streams"))
        audio_status="no_audio_track" if not has_audio else "transcription_failed"
        if has_audio:
            timed=transcribe_uploaded_media_with_segments(path,tmpdir,client.with_options(timeout=55.0,max_retries=0))
            transcript=str(timed.get("transcript") or "").strip(); segments=timed.get("transcriptSegments") or []
            audio_status="transcribed" if transcript else "no_speech_detected"
    except Exception as exc:
        # Diagnostic category only; never expose tokens, CDN queries or provider errors.
        print("UGC_INSTAGRAM_AUDIO_RECOVERY", type(exc).__name__, flush=True)
    post=_ig_post_metadata(info)
    context=dict(payload.context or {})
    if post["adText"]: context["adText"]=post["adText"]
    if post["advertiserName"]: context["advertiserName"]=post["advertiserName"]
    result=_run_visual_analysis_from_path(video_path=path,tmpdir=tmpdir,transcript=transcript,language=payload.language,context=context)
    result.update({"recoveredTranscript":transcript,"recoveredTranscriptSegments":segments,"recoveredAudioStatus":audio_status,"recoveredMediaUrl":_ig_progressive_url(info),"recoveredPost":post})
    return result

@app.post("/visual-analyze")
def visual_analyze(payload: VisualAnalysisRequest):
    if not payload.url:
        raise HTTPException(status_code=400, detail="Missing url")

    with tempfile.TemporaryDirectory() as tmpdir:
        if _ig_post_code(payload.url):
            return _ig_analyze_same_asset(payload, tmpdir)
        video_path = _download_video_for_visuals(payload.url, tmpdir)
        return _run_visual_analysis_from_path(
            video_path=video_path,
            tmpdir=tmpdir,
            transcript=payload.transcript,
            language=payload.language,
            context=payload.context,
        )


@app.post("/visual-analyze-upload")
async def visual_analyze_upload(
    file: UploadFile = File(...),
    transcript: str = Form(""),
    language: str = Form("French"),
    context: str = Form("{}"),
):
    # Endpoint de test/production pour les fichiers vidéo envoyés directement.
    # Il permet de valider le moteur visuel sans dépendre des protections anti-bot
    # de YouTube, TikTok ou d'un hébergeur tiers.
    try:
        parsed_context = json.loads(context or "{}")
        if not isinstance(parsed_context, dict):
            parsed_context = {}
    except Exception:
        parsed_context = {}

    with tempfile.TemporaryDirectory() as tmpdir:
        suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
        input_path = Path(tmpdir) / f"visual-upload{suffix}"
        await save_upload(file, input_path)

        if not input_path.exists() or input_path.stat().st_size == 0:
            raise HTTPException(status_code=422, detail="Fichier vidéo vide")

        return _run_visual_analysis_from_path(
            video_path=input_path,
            tmpdir=tmpdir,
            transcript=transcript,
            language=language,
            context=parsed_context,
        )


def clean_text(value):
    return value.strip() if isinstance(value, str) and value.strip() else "-"


def analyze_transcript(transcript, platform="-", product="-", audience="-", notes="-"):
    prompt = f"""
Tu es un expert senior en UGC ads, creative strategy et performance marketing.

Analyse cette vidéo comme une agence marketing professionnelle.

Contexte :
- Plateforme : {platform}
- Produit / Offre : {product}
- Audience : {audience}
- Notes : {notes}

Transcript réel :
\"\"\"
{transcript}
\"\"\"

Réponds uniquement en JSON valide, sans markdown.
N’invente aucun CTA, score, preuve, métrique ou élément visuel qui n’est pas dans le transcript ou le contexte. Ne produis aucune hypothèse de performance ou réaction psychologique supposée. Cite les paroles et distingue les déclarations des faits vérifiés.
Le champ viralScore doit rester vide, car aucune donnée de performance réelle n’est fournie.

Format :
{{
  "transcript": "",
  "summary": "",
  "hook": "",
  "structure": "",
  "angle": "",
  "psychology": ["", ""],
  "strengths": ["", ""],
  "weaknesses": ["", ""],
  "recreateIdeas": ["", ""],
  "similarHooks": ["", ""],
  "similarAngles": ["", ""],
  "scriptPrompt": "",
  "viralScore": "",
  "whyItWorks": ["", ""],
  "howToBeat": ["", ""],
  "adsAngles": ["", ""],
  "creativeType": ""
}}
"""

    completion = client.chat.completions.create(
        model=os.getenv("OPENAI_ANALYSIS_MODEL", "gpt-4.1-mini"),
        temperature=0.5,
        messages=[
            {
                "role": "system",
                "content": "Tu es un expert marketing UGC. Tu réponds uniquement en JSON valide complet.",
            },
            {"role": "user", "content": prompt},
        ],
    )

    import json
    raw = completion.choices[0].message.content or "{}"
    raw = raw.strip().replace("```json", "").replace("```", "").strip()

    try:
        parsed = json.loads(raw)
    except Exception:
        parsed = {}

    def string_list(name):
        value = parsed.get(name)
        if not isinstance(value, list):
            return []
        return [item.strip() for item in value if isinstance(item, str) and item.strip()]

    return {
        "transcript": transcript,
        "summary": parsed.get("summary") or "Analyse non disponible avec les éléments reçus.",
        "hook": parsed.get("hook") or "Hook non déterminable avec les éléments reçus.",
        "structure": parsed.get("structure") or "Structure non déterminable avec les éléments reçus.",
        "angle": parsed.get("angle") or "Angle non déterminable avec les éléments reçus.",
        "psychology": string_list("psychology"),
        "strengths": string_list("strengths"),
        "weaknesses": string_list("weaknesses"),
        "recreateIdeas": string_list("recreateIdeas"),
        "similarHooks": string_list("similarHooks"),
        "similarAngles": string_list("similarAngles"),
        "scriptPrompt": parsed.get("scriptPrompt") or "",
        "viralScore": "",
        "whyItWorks": string_list("whyItWorks"),
        "howToBeat": string_list("howToBeat"),
        "adsAngles": string_list("adsAngles"),
        "creativeType": parsed.get("creativeType") or "Créatif non déterminé",
    }


@app.get("/")
def health():
    return {"ok": True, "service": "ugc-growth-video-worker"}


@app.post("/transcribe")
def transcribe_video(payload: VideoRequest):
    if not payload.url:
        raise HTTPException(status_code=400, detail="Missing url")

    with tempfile.TemporaryDirectory() as tmpdir:
        output_template = str(Path(tmpdir) / "audio.%(ext)s")
        audio_path = str(Path(tmpdir) / "audio.mp3")

        try:
            subprocess.run(
                [
                    "yt-dlp",
                    "-x",
                    "--audio-format",
                    "mp3",
                    "--audio-quality",
                    "0",
                    "-o",
                    output_template,
                    payload.url,
                ],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=120,
            )

            if not Path(audio_path).exists():
                files = list(Path(tmpdir).glob("audio.*"))
                if not files:
                    raise HTTPException(status_code=500, detail="Audio extraction failed")
                audio_path = str(files[0])

            if payload.includeSegments:
                timed = transcribe_uploaded_media_with_segments(
                    Path(audio_path), tmpdir
                )
                return {
                    **timed,
                    "sourceUrl": payload.url
                }

            with open(audio_path, "rb") as audio_file:
                transcript = client.audio.transcriptions.create(
                    model="whisper-1",
                    file=audio_file,
                )

            return {"transcript": transcript.text, "sourceUrl": payload.url}

        except subprocess.TimeoutExpired:
            raise HTTPException(status_code=504, detail="Video download timeout")
        except subprocess.CalledProcessError as e:
            raise HTTPException(
                status_code=500,
                detail=f"yt-dlp failed: {e.stderr[-1000:] if e.stderr else 'unknown error'}",
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload-transcribe")
async def upload_transcribe(file: UploadFile = File(...)):
    if not file:
        raise HTTPException(status_code=400, detail="Missing file")

    with tempfile.TemporaryDirectory() as tmpdir:
        safe_name = Path(file.filename or "upload.bin").name
        input_path = Path(tmpdir) / safe_name

        try:
            await save_upload(file, input_path)
            try:
                timed = transcribe_uploaded_media_with_segments(input_path, tmpdir)
            except Exception:
                # Keep the existing working transcription path in case timestamp mode fails.
                timed = {"transcript": transcribe_uploaded_media(input_path, tmpdir), "transcriptSegments": []}
            transcript = timed["transcript"]

            if not transcript.strip():
                raise HTTPException(status_code=422, detail="Transcript vide")

            return {
                "success": True,
                "noStorage": True,
                "filename": safe_name,
                "transcript": transcript,
                "transcriptSegments": timed["transcriptSegments"],
            }
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))


@app.post("/upload-analyze")
async def upload_analyze(
    file: UploadFile = File(...),
    platform: str = Form("-"),
    product: str = Form("-"),
    audience: str = Form("-"),
    notes: str = Form("-"),
):
    if not file:
        raise HTTPException(status_code=400, detail="Missing file")

    with tempfile.TemporaryDirectory() as tmpdir:
        safe_name = Path(file.filename or "upload.bin").name
        input_path = Path(tmpdir) / safe_name

        try:
            await save_upload(file, input_path)
            transcript = transcribe_uploaded_media(input_path, tmpdir)

            if not transcript.strip():
                raise HTTPException(status_code=422, detail="Transcript vide")

            result = analyze_transcript(
                transcript=transcript,
                platform=clean_text(platform),
                product=clean_text(product),
                audience=clean_text(audience),
                notes=clean_text(notes),
            )

            return {
                "success": True,
                "noStorage": True,
                "filename": safe_name,
                **result,
            }

        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))


# UGC_DIRECT_CAPTURE_NORMALIZE — authenticated, bounded raw WebM upload.
# Same checks as the local capture route; no AI request is performed here.
_CAPTURE_MAX_BYTES = 90 * 1024 * 1024
_capture_normalize_lock = asyncio.Lock()

def _normalize_capture_file(input_path: Path, output_path: Path):
    def run(args, timeout):
        return subprocess.run(args, check=True, timeout=timeout,
                              capture_output=True, text=True)
    ffmpeg = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
              "-protocol_whitelist", "file,pipe", "-f", "matroska", "-i", str(input_path)]
    run(ffmpeg + ["-map", "0:v:0", "-map", "0:a:0", "-c", "copy",
                   "-map_metadata", "-1", "-map_chapters", "-1",
                   "-f", "webm", "-y", str(output_path)], 60)
    probe = run(["ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe",
                 "-show_entries", "format=duration:stream=codec_type",
                 "-of", "json", str(output_path)], 15)
    data = json.loads(probe.stdout)
    duration = float(data.get("format", {}).get("duration", 0))
    tracks = {s.get("codec_type") for s in data.get("streams", [])}
    if not (0 < duration <= 185) or not {"video", "audio"}.issubset(tracks):
        raise HTTPException(422, "Durée ou pistes de capture invalides.")
    audio = run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "info",
                 "-nostats", "-xerror", "-protocol_whitelist", "file,pipe",
                 "-f", "matroska", "-i", str(output_path), "-map", "0:a:0",
                 "-vn", "-sn", "-dn", "-af", "volumedetect", "-f", "null", "-"], 30)
    peak_match = re.search(r"max_volume:\s*(-?(?:\d+(?:\.\d+)?|inf))\s*dB",
                           audio.stderr, re.IGNORECASE)
    if not peak_match:
        raise HTTPException(422, "Signal audio non vérifiable.")
    peak = float(peak_match.group(1))
    if not (-70 < peak <= 0):
        raise HTTPException(422, "Capture silencieuse ou signal audio invalide. Activez le son et recommencez.")
    if not 0 < output_path.stat().st_size <= _CAPTURE_MAX_BYTES:
        raise HTTPException(422, "Fichier normalisé invalide.")
    return duration, peak

@app.post("/normalize-capture")
async def normalize_capture(request: Request):
    # The existing middleware consumes the path-scoped one-time ticket first.
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "video/webm":
        raise HTTPException(415, "Fichier WebM requis.")
    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            length = int(declared)
        except ValueError:
            raise HTTPException(400, "Taille invalide.")
        if length <= 0:
            raise HTTPException(400, "Capture vide.")
        if length > _CAPTURE_MAX_BYTES:
            raise HTTPException(413, "Capture trop volumineuse.")
    if _capture_normalize_lock.locked():
        raise HTTPException(429, "Une capture est déjà en cours de préparation.")
    async with _capture_normalize_lock:
        with tempfile.TemporaryDirectory(prefix="ugc-capture-") as directory:
            input_path = Path(directory) / "capture.webm"
            output_path = Path(directory) / "normalized.webm"
            total = 0
            try:
                with input_path.open("wb") as target:
                    async for chunk in request.stream():
                        total += len(chunk)
                        if total > _CAPTURE_MAX_BYTES:
                            raise HTTPException(413, "Capture trop volumineuse.")
                        target.write(chunk)
                if not total:
                    raise HTTPException(400, "Capture vide.")
                # Keep the temporary directory alive if the HTTP task is cancelled.
                task = asyncio.create_task(asyncio.to_thread(
                    _normalize_capture_file, input_path, output_path))
                try:
                    duration, peak = await asyncio.shield(task)
                except asyncio.CancelledError:
                    try:
                        await task
                    finally:
                        raise
                return Response(content=output_path.read_bytes(),
                    media_type="video/webm",
                    headers={"X-UGC-Duration": str(duration),
                             "X-UGC-Audio-Peak": str(peak),
                             "Cache-Control": "no-store"})
            except HTTPException:
                raise
            except (subprocess.SubprocessError, OSError, ValueError, KeyError):
                raise HTTPException(422, "Normalisation de la capture impossible. Recommencez.")
