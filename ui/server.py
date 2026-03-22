from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import sys
import tempfile
import threading
from bisect import bisect_left
from typing import Any, Optional

import uvicorn
from starlette.applications import Starlette
from starlette.responses import FileResponse, JSONResponse
from starlette.responses import HTMLResponse, Response
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect
from starlette.datastructures import UploadFile


def get_project_root() -> str:
    """Get the project root directory."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_data_dir() -> str:
    """Get the data directory path."""
    return os.path.join(get_project_root(), "data")


def get_output_dir() -> str:
    """Get the output directory path."""
    return os.path.join(get_data_dir(), "output")


def get_videos_dir() -> str:
    """Get the videos storage directory."""
    return os.path.join(get_data_dir(), "videos")


# Current selected video name (folder name)
_current_video_name = None


def set_current_video(video_name: str = None) -> None:
    """Set the current video for display."""
    global _current_video_name
    _current_video_name = video_name


def get_current_video() -> Optional[str]:
    """Get the current video name."""
    return _current_video_name


def get_video_output_dir(video_name: str) -> str:
    """Get the output directory for a specific video."""
    return os.path.join(get_output_dir(), video_name)


def get_video_path(video_name: str) -> Optional[str]:
    """Get the video file path for a given video name."""
    videos_dir = get_videos_dir()
    if not os.path.exists(videos_dir):
        return None

    # Try to find video file with the video name
    for ext in [".mp4", ".mov", ".mkv", ".webm"]:
        path = os.path.join(videos_dir, video_name + ext)
        if os.path.exists(path):
            return path

    # Check video_meta.json for original path
    video_output_dir = get_video_output_dir(video_name)
    meta_path = os.path.join(video_output_dir, "video_meta.json")
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
                original_path = meta.get("video_path", "")
                if original_path and os.path.exists(original_path):
                    return original_path
        except Exception:
            pass

    return None


def get_processed_videos() -> list:
    """Get list of all processed videos."""
    output_dir = get_output_dir()
    videos = []

    if not os.path.exists(output_dir):
        return videos

    for item in os.listdir(output_dir):
        video_dir = os.path.join(output_dir, item)
        if not os.path.isdir(video_dir):
            continue

        final_path = os.path.join(video_dir, "final_emotions.json")
        if os.path.exists(final_path):
            # Get additional info
            meta_path = os.path.join(video_dir, "video_meta.json")
            video_path = ""
            processed_at = ""

            if os.path.exists(meta_path):
                try:
                    with open(meta_path, "r", encoding="utf-8") as f:
                        meta = json.load(f)
                        video_path = meta.get("video_path", "")
                        processed_at = meta.get("processed_at", "")
                except Exception:
                    pass

            videos.append({
                "name": item,
                "video_path": video_path,
                "processed_at": processed_at
            })

    # Newest first so auto-select and list order match “连续上传”预期
    videos.sort(key=lambda v: v.get("processed_at") or "", reverse=True)

    return videos


def _clamp(x: float, lo: float, hi: float) -> float:
    """Clamp a float value into the closed interval [lo, hi]."""
    return max(lo, min(hi, x))


def _compute_score_0_100(valence: float, arousal: float) -> int:
    """Compute a 0~100 intensity score from valence/arousal (both expected in [-1,1]/[0,1])."""
    a = _clamp(float(arousal), 0.0, 1.0)
    v = _clamp(abs(float(valence)), 0.0, 1.0)
    intensity = 0.65 * a + 0.35 * v
    return int(round(_clamp(intensity, 0.0, 1.0) * 100.0))


def _safe_float(v: Any, default: float = 0.0) -> float:
    """Convert a value to float; return default on failure."""
    try:
        return float(v)
    except Exception:
        return float(default)


def _read_json(path: str) -> Any:
    """Read and parse a JSON file as Python objects."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_final_items(path_final_list: str) -> list[dict[str, Any]]:
    """Load `final_emotions.json` as a list of dict items (or empty list)."""
    if not os.path.exists(path_final_list):
        return []
    data = _read_json(path_final_list)
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    return []


def _load_multimodal_items(path_multimodal: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load `multimodal.json` as list items plus its optional `_meta` dict."""
    if not os.path.exists(path_multimodal):
        return [], {}
    data = _read_json(path_multimodal)
    if not isinstance(data, dict):
        return [], {}
    meta = data.get("_meta") if isinstance(data.get("_meta"), dict) else {}
    items: list[dict[str, Any]] = []
    for k, v in data.items():
        if k == "_meta":
            continue
        if isinstance(v, dict):
            items.append(v)
    return items, meta


def _ts_key(ts: float) -> str:
    """Generate a stable string key for timestamps to merge records."""
    return f"{float(ts):.3f}"


def _merge_details(a: Any, b: Any) -> dict[str, Any]:
    """Merge `details` dicts: overlay keys override base keys."""
    base: dict[str, Any] = dict(a) if isinstance(a, dict) else {}
    if isinstance(b, dict):
        for k, v in b.items():
            base[k] = v
    return base


def _merge_records(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Merge two record dicts; `details` is deep-merged, other keys are overwritten."""
    merged = dict(base)
    for k, v in overlay.items():
        if k == "details":
            merged["details"] = _merge_details(merged.get("details"), v)
        else:
            merged[k] = v
    return merged


def _normalize_record(it: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Normalize a raw record into UI schema: timestamp/primary_emotion/valence/arousal/score/text/details."""
    ts = _safe_float(it.get("timestamp", 0.0), 0.0)
    valence = _safe_float(it.get("valence", 0.0), 0.0)
    arousal = _safe_float(it.get("arousal", 0.0), 0.0)
    primary_emotion = str(it.get("primary_emotion", "neutral") or "neutral")
    payload: dict[str, Any] = {
        "timestamp": ts,
        "primary_emotion": primary_emotion,
        "valence": valence,
        "arousal": arousal,
        "score": _compute_score_0_100(valence, arousal),
        "text": it.get("text", "") or "",
        "details": it.get("details", {}) if isinstance(it.get("details", {}), dict) else {},
    }
    if "fusion_weights" in it:
        payload["fusion_weights"] = it.get("fusion_weights")
    return payload


def load_emotion_timeline(
    path_final_list: str = None,
    path_multimodal: str = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load and merge emotion timeline from `final_emotions.json` and `multimodal.json`."""
    # Use video-specific directory if set
    video_name = get_current_video()
    if video_name:
        video_output_dir = get_video_output_dir(video_name)
    else:
        video_output_dir = get_output_dir()

    if path_final_list is None:
        path_final_list = os.path.join(video_output_dir, "final_emotions.json")
    if path_multimodal is None:
        path_multimodal = os.path.join(video_output_dir, "multimodal.json")

    final_items = _load_final_items(path_final_list)
    multimodal_items, meta = _load_multimodal_items(path_multimodal)

    base_by_ts: dict[str, dict[str, Any]] = {}
    for it in multimodal_items:
        ts = _safe_float(it.get("timestamp", 0.0), 0.0)
        base_by_ts[_ts_key(ts)] = dict(it)

    for it in final_items:
        ts = _safe_float(it.get("timestamp", 0.0), 0.0)
        k = _ts_key(ts)
        if k in base_by_ts:
            base_by_ts[k] = _merge_records(base_by_ts[k], dict(it))
        else:
            base_by_ts[k] = dict(it)

    normalized: list[dict[str, Any]] = []
    for it in base_by_ts.values():
        rec = _normalize_record(it)
        if rec is not None:
            normalized.append(rec)
    normalized.sort(key=lambda x: float(x.get("timestamp", 0.0)))
    return normalized, meta


# Reload timeline when current video changes
def reload_timeline() -> None:
    """Reload the global timeline based on current video."""
    global _TIMELINE, _TIMELINE_TS, _META
    _TIMELINE, _META = load_emotion_timeline()
    _TIMELINE_TS = [float(x.get("timestamp", 0.0)) for x in _TIMELINE]


async def http_api_videos(_: Any) -> JSONResponse:
    """Return list of all processed videos."""
    videos = get_processed_videos()
    return JSONResponse({"videos": videos})


async def http_api_select_video(request: Any) -> JSONResponse:
    """Select a video to display."""
    try:
        body = await request.json()
        video_name = body.get("name")
    except Exception:
        return JSONResponse({"error": "Invalid request"}, status_code=400)

    if not video_name:
        return JSONResponse({"error": "Video name required"}, status_code=400)

    video_output_dir = get_video_output_dir(video_name)
    if not os.path.exists(video_output_dir):
        return JSONResponse({"error": "Video not found"}, status_code=404)

    set_current_video(video_name)
    reload_timeline()

    return JSONResponse({
        "success": True,
        "video_name": video_name,
        "video_path": get_video_path(video_name)
    })


async def http_api_current_video(_: Any) -> JSONResponse:
    """Get current video info."""
    video_name = get_current_video()
    if not video_name:
        return JSONResponse({"current": None})

    return JSONResponse({
        "current": {
            "name": video_name,
            "video_path": get_video_path(video_name)
        }
    })


async def http_api_upload_video(request: Any) -> JSONResponse:
    """Upload a video file and optionally trigger analysis."""
    try:
        content_type = request.headers.get("content-type", "")
        if "multipart/form-data" not in content_type:
            return JSONResponse({"error": "Expected multipart/form-data"}, status_code=400)

        form = await request.form()

        # Get the uploaded file
        file = form.get("file")
        if not file:
            return JSONResponse({"error": "No file provided"}, status_code=400)

        # Get filename
        filename = file.filename
        if not filename:
            return JSONResponse({"error": "No filename"}, status_code=400)

        # Check file extension
        ext = os.path.splitext(filename)[1].lower()
        if ext not in [".mp4", ".mov", ".mkv", ".webm"]:
            return JSONResponse({"error": "Unsupported file type"}, status_code=400)

        # Create videos directory if needed
        videos_dir = get_videos_dir()
        os.makedirs(videos_dir, exist_ok=True)

        # Unique on-disk name so consecutive uploads with the same filename do not overwrite
        base_stem = os.path.splitext(filename)[0]
        video_name = base_stem
        save_name = filename
        video_path = os.path.join(videos_dir, save_name)
        n = 1
        while os.path.exists(video_path):
            video_name = f"{base_stem}_{n}"
            save_name = video_name + ext
            video_path = os.path.join(videos_dir, save_name)
            n += 1

        # Save video file
        with open(video_path, "wb") as f:
            content = await file.read()
            f.write(content)

        return JSONResponse({
            "success": True,
            "video_name": video_name,
            "video_path": video_path,
            "message": f"Video uploaded successfully"
        })

    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


def _run_analysis_in_background(video_path: str, video_name: str) -> None:
    """Run analysis in a background thread."""
    try:
        import sys
        project_root = get_project_root()
        sys.path.insert(0, project_root)
        from src.analyzer import LLMVideoAnalyzer

        config_path = os.path.join(project_root, "config.yaml")
        analyzer = LLMVideoAnalyzer(video_path, config_path)
        analyzer.run()
        print(f"Analysis completed for {video_name}")
    except Exception as e:
        print(f"Analysis failed for {video_name}: {e}")
        import traceback
        traceback.print_exc()


async def http_api_analyze_video(request: Any) -> JSONResponse:
    """Trigger analysis for a video."""
    try:
        body = await request.json()
        video_name = body.get("video_name")
        video_path = body.get("video_path")
    except Exception:
        return JSONResponse({"error": "Invalid request"}, status_code=400)

    if not video_name:
        return JSONResponse({"error": "Video name required"}, status_code=400)

    # If no path provided, try to find it
    if not video_path:
        video_path = get_video_path(video_name)

    if not video_path or not os.path.exists(video_path):
        return JSONResponse({"error": "Video file not found"}, status_code=404)

    # Check if already processed
    video_output_dir = get_video_output_dir(video_name)
    final_path = os.path.join(video_output_dir, "final_emotions.json")
    if os.path.exists(final_path):
        return JSONResponse({
            "already_processed": True,
            "video_name": video_name,
            "output_dir": video_output_dir
        })

    # Run analysis in background
    thread = threading.Thread(target=_run_analysis_in_background, args=(video_path, video_name))
    thread.daemon = True
    thread.start()

    return JSONResponse({
        "success": True,
        "message": "Analysis started in background",
        "video_name": video_name
    })


async def http_api_check_processed(request: Any) -> JSONResponse:
    """Check if a video has been processed."""
    try:
        body = await request.json()
        video_name = body.get("video_name")
    except Exception:
        return JSONResponse({"error": "Invalid request"}, status_code=400)

    if not video_name:
        return JSONResponse({"error": "Video name required"}, status_code=400)

    video_output_dir = get_video_output_dir(video_name)
    final_path = os.path.join(video_output_dir, "final_emotions.json")

    return JSONResponse({
        "processed": os.path.exists(final_path),
        "video_name": video_name,
        "output_dir": video_output_dir
    })


async def http_api_delete_video(request: Any) -> JSONResponse:
    """Delete a processed video's analysis data (and optionally the video file)."""
    try:
        body = await request.json()
        video_name = body.get("name")
        delete_file = body.get("delete_file", False)
    except Exception:
        return JSONResponse({"error": "Invalid request"}, status_code=400)

    if not video_name:
        return JSONResponse({"error": "Video name required"}, status_code=400)

    video_output_dir = get_video_output_dir(video_name)
    if not os.path.isdir(video_output_dir):
        return JSONResponse({"error": "Video not found or not processed"}, status_code=404)

    try:
        shutil.rmtree(video_output_dir)
    except Exception as e:
        return JSONResponse({"error": f"Failed to delete: {e}"}, status_code=500)

    if delete_file:
        video_path = get_video_path(video_name)
        if video_path and os.path.isfile(video_path):
            try:
                os.remove(video_path)
            except Exception:
                pass

    if get_current_video() == video_name:
        set_current_video(None)
        reload_timeline()

    return JSONResponse({"success": True, "video_name": video_name})


def _neutral_state(t: float) -> dict[str, Any]:
    """Generate a neutral emotion payload for missing data."""
    return {
        "timestamp": float(t),
        "primary_emotion": "neutral",
        "valence": 0.0,
        "arousal": 0.0,
        "score": 0,
        "text": "",
        "details": {},
    }


def _find_state_by_time(timeline: list[dict[str, Any]], ts_sorted: list[float], t: float) -> dict[str, Any]:
    """Find nearest timeline record by time (seconds) using binary search."""
    if not timeline or not ts_sorted:
        return _neutral_state(t)

    target = float(t)
    idx = bisect_left(ts_sorted, target)
    if idx <= 0:
        return dict(timeline[0])
    if idx >= len(ts_sorted):
        return dict(timeline[-1])

    left_i = idx - 1
    right_i = idx
    if abs(ts_sorted[left_i] - target) <= abs(ts_sorted[right_i] - target):
        return dict(timeline[left_i])
    return dict(timeline[right_i])


def _read_ui_html(path: str = None) -> str:
    """Read the UI HTML file from disk."""
    if path is None:
        path = os.path.join(get_project_root(), "ui", "templates", "emotion_ui.html")
    if not os.path.exists(path):
        return "<html><body><h3>Missing emotion_ui.html</h3></body></html>"
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def _pick_port(host: str, port: int, max_tries: int = 20) -> int:
    """Pick an available TCP port by trying `port, port+1, ...`."""
    for i in range(max_tries):
        p = int(port) + i
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.bind((host, p))
            return p
        except OSError:
            continue
        finally:
            try:
                s.close()
            except Exception:
                pass
    return int(port)


async def http_index(_: Any) -> Response:
    """Serve the cover page."""
    path = os.path.join(get_project_root(), "ui", "templates", "cover.html")
    return HTMLResponse(_read_ui_html(path))


async def _http_emotion_ui(_: Any) -> Response:
    """Serve the emotion UI page."""
    path = os.path.join(get_project_root(), "ui", "templates", "emotion_ui.html")
    return HTMLResponse(_read_ui_html(path))


def _guess_video_media_type(path: str) -> str:
    """Guess the proper video media type for FileResponse."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".mp4":
        return "video/mp4"
    if ext == ".webm":
        return "video/webm"
    if ext in {".mov", ".qt"}:
        return "video/quicktime"
    if ext == ".mkv":
        return "video/x-matroska"
    return "application/octet-stream"


def _resolve_video_path(configured_path: str = None) -> Optional[str]:
    """Resolve video path from current video or configured path."""
    video_name = get_current_video()
    if video_name:
        video_path = get_video_path(video_name)
        if video_path:
            return video_path

    if configured_path and os.path.exists(configured_path):
        return configured_path

    # Try data/videos/ directory first
    videos_dir = os.path.join(get_data_dir(), "videos")
    if os.path.exists(videos_dir):
        for f in os.listdir(videos_dir):
            full = os.path.join(videos_dir, f)
            if not os.path.isfile(full):
                continue
            if os.path.splitext(f)[1].lower() in {".mp4", ".mov", ".mkv", ".webm"}:
                return full

    # Fallback to project root
    if configured_path and not os.path.isabs(configured_path):
        try_path = os.path.join(get_project_root(), configured_path)
        if os.path.exists(try_path):
            return try_path

    candidates: list[str] = []
    for base in [get_project_root(), "."]:
        try:
            for f in os.listdir(base):
                full = os.path.join(base, f) if base != "." else f
                if not os.path.isfile(full):
                    continue
                if os.path.splitext(f)[1].lower() in {".mp4", ".mov", ".mkv", ".webm"}:
                    candidates.append(full)
        except OSError:
            continue
    if not candidates:
        return None
    candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return candidates[0]


async def http_video(request: Any) -> Response:
    """Serve the video file. When no ?video= is given, resolve a default and sync timeline to it."""
    video_name = request.query_params.get("video")
    if video_name:
        video_path = get_video_path(video_name)
        if video_path and os.path.exists(video_path):
            return FileResponse(video_path, media_type=_guess_video_media_type(video_path))

    # Fallback: resolve default video and sync current video + timeline so playback and emotion data match
    configured = os.getenv("EMO_UI_VIDEO", "video.mp4")
    video_path = _resolve_video_path(configured)
    if not video_path:
        return Response("video not found", status_code=404)
    default_name = os.path.splitext(os.path.basename(video_path))[0]
    set_current_video(default_name)
    reload_timeline()
    return FileResponse(video_path, media_type=_guess_video_media_type(video_path))


async def ws_emotion(websocket: WebSocket) -> None:
    """WebSocket endpoint: client sends current video time; server returns nearest emotion state."""
    await websocket.accept()
    try:
        while True:
            msg = await websocket.receive_text()
            try:
                obj = json.loads(msg)
            except Exception:
                continue

            if obj.get("type") == "t":
                t = float(obj.get("t", 0.0))
                payload = _find_state_by_time(_TIMELINE, _TIMELINE_TS, t)
                await websocket.send_json(payload)
            elif obj.get("type") == "ping":
                await websocket.send_json({"type": "pong"})
    except WebSocketDisconnect:
        return


# Load timeline on startup
output_dir = get_output_dir()
_TIMELINE, _META = load_emotion_timeline(
    path_final_list=os.path.join(output_dir, "final_emotions.json"),
    path_multimodal=os.path.join(output_dir, "multimodal.json"),
)
_TIMELINE_TS = [float(x.get("timestamp", 0.0)) for x in _TIMELINE]

app = Starlette(
    debug=False,
    routes=[
        Route("/", http_index, methods=["GET"]),
        Route("/emotion_ui", _http_emotion_ui, methods=["GET"]),
        Route("/video", http_video, methods=["GET"]),
        Route("/api/videos", http_api_videos, methods=["GET"]),
        Route("/api/select", http_api_select_video, methods=["POST"]),
        Route("/api/current", http_api_current_video, methods=["GET"]),
        Route("/api/upload", http_api_upload_video, methods=["POST"]),
        Route("/api/analyze", http_api_analyze_video, methods=["POST"]),
        Route("/api/check-processed", http_api_check_processed, methods=["POST"]),
        Route("/api/delete-video", http_api_delete_video, methods=["POST"]),
        WebSocketRoute("/ws", ws_emotion),
    ],
)


def main() -> None:
    """Start local HTTP server for UI + video + emotion websocket."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default=os.getenv("EMO_UI_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.getenv("EMO_UI_PORT", "8080")))
    parser.add_argument("--video", type=str, default=os.getenv("EMO_UI_VIDEO", "video.mp4"))
    args = parser.parse_args()

    host = str(args.host)
    port = _pick_port(host, int(args.port))
    os.environ["EMO_UI_VIDEO"] = str(args.video)

    # When binding to 0.0.0.0, show localhost/127.0.0.1 so the user can copy-paste into browser
    if host == "0.0.0.0":
        print(f"UI Server started at: http://127.0.0.1:{port}  (or http://localhost:{port})")
        print(f"  Tip: If you need LAN access, use your machine's local IP (e.g. http://<your-ip>:{port})")
    else:
        print(f"UI Server started at: http://{host}:{port}")
    print(f"Data directory: {get_data_dir()}")
    print(f"Output directory: {get_output_dir()}")
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
