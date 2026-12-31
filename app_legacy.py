from __future__ import annotations

import json
import os
import shutil
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

from processor import (
    load_image, rgb_to_data_url, serialize_stage,
    stage_color, stage_enhancement, stage_smoothing, stage_sharpening,
    stage_segmentation, stage_region_processing, stage_morphology,
    stage_landcover, chatbot_response,
)

BASE_DIR = Path(__file__).resolve().parent
RUNTIME_DIR = BASE_DIR / "runtime"
RUNTIME_DIR.mkdir(exist_ok=True)

ALLOWED = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
JOBS = {}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 120 * 1024 * 1024


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/upload")
def upload():
    if "image" not in request.files:
        return jsonify({"error": "No image file was supplied."}), 400
    f = request.files["image"]
    if not f.filename:
        return jsonify({"error": "Please choose an image."}), 400
    filename = secure_filename(f.filename)
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED:
        return jsonify({"error": "Supported formats: JPG, JPEG, PNG, TIF and TIFF."}), 400

    job_id = uuid.uuid4().hex[:12]
    job_dir = RUNTIME_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    path = job_dir / filename
    f.save(path)

    try:
        loaded = load_image(path)
    except Exception as e:
        shutil.rmtree(job_dir, ignore_errors=True)
        return jsonify({"error": f"Could not read the image: {e}"}), 400

    JOBS[job_id] = {
        "created": time.time(),
        "path": str(path),
        "metadata": loaded.metadata,
        "original_rgb": loaded.rgb.copy(),
        "current_rgb": loaded.rgb.copy(),
        "binary": None,
        "landcover": None,
        "history": [],
    }

    return jsonify({
        "job_id": job_id,
        "metadata": loaded.metadata,
        "preview": rgb_to_data_url(loaded.rgb),
        "message": "Image loaded successfully. The working preview is normalized and resized only when required for browser-safe processing.",
    })


def _job(job_id):
    state = JOBS.get(job_id)
    if not state:
        return None, (jsonify({"error": "Session not found. Upload the image again."}), 404)
    return state, None


@app.post("/api/process/<stage>")
def process_stage(stage):
    payload = request.get_json(silent=True) or {}
    job_id = payload.get("job_id")
    state, err = _job(job_id)
    if err:
        return err

    t0 = time.perf_counter()
    rgb = state["current_rgb"]

    try:
        if stage == "color":
            result = stage_color(rgb)

        elif stage == "enhancement":
            gamma = float(payload.get("gamma", 0.8))
            result = stage_enhancement(rgb, gamma=gamma)
            choice = payload.get("choice", "hist_eq")
            if choice == "negative":
                result["selected"] = result["outputs"]["Negative"]
            elif choice == "gamma":
                result["selected"] = next(v for k, v in result["outputs"].items() if k.startswith("Gamma"))
            elif choice == "stretch":
                result["selected"] = result["outputs"]["Contrast Stretch"]
            else:
                result["selected"] = result["outputs"]["Histogram Equalized"]
            result["metrics"]["user_selected"] = choice
            state["current_rgb"] = result["selected"].copy()

        elif stage == "smoothing":
            kernel = int(payload.get("kernel", 3))
            result = stage_smoothing(rgb, kernel=kernel)
            choice = payload.get("choice", "auto")
            if choice == "mean":
                result["selected"] = next(v for k, v in result["outputs"].items() if k.startswith("Mean"))
            elif choice == "gaussian":
                result["selected"] = next(v for k, v in result["outputs"].items() if k.startswith("Gaussian"))
            elif choice == "median":
                result["selected"] = next(v for k, v in result["outputs"].items() if k.startswith("Median"))
            result["metrics"]["user_selected"] = choice
            state["current_rgb"] = result["selected"].copy()

        elif stage == "sharpening":
            high_boost = float(payload.get("high_boost", 1.5))
            result = stage_sharpening(rgb, high_boost_a=high_boost)
            choice = payload.get("choice", "highboost")
            if choice == "laplacian":
                result["selected"] = result["outputs"]["Laplacian Sharpened"]
            elif choice == "gradient":
                result["selected"] = result["outputs"]["Gradient Sharpened"]
            else:
                result["selected"] = next(v for k, v in result["outputs"].items() if k.startswith("High-Boost"))
            result["metrics"]["user_selected"] = choice
            state["current_rgb"] = result["selected"].copy()

        elif stage == "segmentation":
            result = stage_segmentation(rgb)
            choice = payload.get("choice", "otsu")
            if choice == "adaptive":
                result["selected"] = result["outputs"]["Adaptive Threshold"]
            else:
                result["selected"] = next(v for k, v in result["outputs"].items() if k.startswith("Otsu Binary"))
            result["metrics"]["user_selected"] = choice
            state["binary"] = result["selected"].copy()

        elif stage == "region":
            if state["binary"] is None:
                seg = stage_segmentation(rgb)
                state["binary"] = seg["selected"].copy()
            seed = payload.get("seed")
            seed_tuple = None
            if isinstance(seed, dict) and "x" in seed and "y" in seed:
                seed_tuple = (int(seed["x"]), int(seed["y"]))
            threshold = float(payload.get("threshold", 18))
            connectivity = int(payload.get("connectivity", 8))
            result = stage_region_processing(
                rgb, state["binary"], seed=seed_tuple,
                threshold=threshold, connectivity=connectivity
            )
            state["binary"] = result["selected"].copy()

        elif stage == "morphology":
            if state["binary"] is None:
                seg = stage_segmentation(rgb)
                state["binary"] = seg["selected"].copy()
            kernel = int(payload.get("kernel", 3))
            iterations = int(payload.get("iterations", 1))
            result = stage_morphology(state["binary"], kernel_size=kernel, iterations=iterations)
            state["binary"] = result["selected"].copy()

        elif stage == "landcover":
            # Use the normalized acquisition RGB for colour-based land-cover labeling so that
            # enhancement/sharpening do not distort the scene's colour relationships.
            result = stage_landcover(state["original_rgb"])
            result["note"] += " Classification is applied to the normalized acquisition RGB, while the earlier DIP stages remain available for segmentation and object preparation."
            state["landcover"] = result["metrics"].copy()
        else:
            return jsonify({"error": "Unknown processing stage."}), 404

        elapsed = (time.perf_counter() - t0) * 1000
        serial = serialize_stage(result)
        serial["elapsed_ms"] = round(elapsed, 1)
        serial["stage"] = stage
        state["history"].append({"stage": stage, "elapsed_ms": round(elapsed, 1), "metrics": result.get("metrics", {})})
        return jsonify(serial)
    except Exception as e:
        return jsonify({"error": f"{stage.title()} processing failed: {e}"}), 500


@app.post("/api/reset")
def reset_pipeline():
    payload = request.get_json(silent=True) or {}
    state, err = _job(payload.get("job_id"))
    if err:
        return err
    state["current_rgb"] = state["original_rgb"].copy()
    state["binary"] = None
    state["landcover"] = None
    state["history"] = []
    return jsonify({"ok": True, "preview": rgb_to_data_url(state["original_rgb"])})


@app.post("/api/chat/start")
def chat_start():
    payload = request.get_json(silent=True) or {}
    state, err = _job(payload.get("job_id"))
    if err:
        return err
    if not state.get("landcover"):
        lc = stage_landcover(state["original_rgb"])
        state["landcover"] = lc["metrics"].copy()
    pct = state["landcover"].get("percentages", {})
    return jsonify({"reply": chatbot_response(pct)})


@app.post("/api/chat")
def chat():
    payload = request.get_json(silent=True) or {}
    state, err = _job(payload.get("job_id"))
    if err:
        return err
    if not state.get("landcover"):
        lc = stage_landcover(state["original_rgb"])
        state["landcover"] = lc["metrics"].copy()
    pct = state["landcover"].get("percentages", {})
    reply = chatbot_response(
        pct,
        category=payload.get("category"),
        question=payload.get("question")
    )
    return jsonify({"reply": reply})


@app.get("/api/report/<job_id>")
def report(job_id):
    state, err = _job(job_id)
    if err:
        return err
    return jsonify({
        "metadata": state["metadata"],
        "history": state["history"],
        "landcover": state.get("landcover"),
        "important_note": (
            "GeoSAT Vision currently uses a classical RGB heuristic baseline for land-cover labeling. "
            "For validated scientific mapping, use sensor-specific spectral bands/indices or a trained and tested classifier."
        )
    })


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "The uploaded file is larger than 120 MB. Please use a smaller TIFF or create a reduced-resolution copy."}), 413


if __name__ == "__main__":
    print("GeoSAT Vision running at http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=True)
