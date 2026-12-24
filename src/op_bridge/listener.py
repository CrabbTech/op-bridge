"""Audio-language observations: a stretch of a recording and a question go to Google's Gemini, in a process of its own."""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import uuid

import numpy as np
import soundfile as sf

from . import gemini
from .analysis import resample
from .jobs import check

DEFAULT_QUESTION = "Describe the sounds in this audio."
MAX_LINE = 65536


def validate_options(start_s, seconds, question, max_tokens, timeout_seconds, model=None, system=None, schema=None):
    if model is not None and model not in gemini.MODELS:
        raise ValueError(f"unsupported Gemini model {model!r}; choose one of {', '.join(gemini.MODELS)}")
    low, high = 256, 4096
    if max_tokens is None:
        max_tokens = high if schema else 2048        # JSON that is cut short is lost, and only what is used is billed
    if not math.isfinite(start_s) or start_s < 0:
        raise ValueError("start_s must be finite and nonnegative")
    if not math.isfinite(seconds) or not 1 <= seconds <= 30:
        raise ValueError("seconds must be between 1 and 30")
    if not isinstance(question, str) or not 1 <= len(question.strip()) <= 1500:
        raise ValueError("question must contain 1–1500 characters")
    if system and len(system) > 4000:
        raise ValueError("what the model is told beforehand must not be longer than 4000 characters")
    if type(max_tokens) is not int or not low <= max_tokens <= high:
        raise ValueError(f"max_tokens must be an integer between {low} and {high}")
    if not math.isfinite(timeout_seconds) or not 10 <= timeout_seconds <= 600:
        raise ValueError("timeout_seconds must be between 10 and 600")
    return max_tokens, model or gemini.DEFAULT_MODEL


def prepare_excerpt(source, destination, start_s, seconds, channels=None, *, pcm16=False):
    source = Path(source).expanduser().resolve(strict=True)
    with sf.SoundFile(source) as stream:
        sr = stream.samplerate
        if not 8000 <= sr <= 192000 or not 1 <= stream.channels <= 32:
            raise ValueError("unsupported source sample rate or channel count")
        selected = channels if channels is not None else list(range(1, min(2, stream.channels) + 1))
        if not selected or len(selected) > 2 or len(set(selected)) != len(selected) or any(type(c) is not int or not 1 <= c <= stream.channels for c in selected):
            raise ValueError("channels must select one or two distinct 1-based source channels")
        begin = round(start_s * sr)
        if begin >= len(stream):
            raise ValueError("start_s is past the end of the recording")
        stream.seek(begin)
        samples = stream.read(min(round(seconds * sr), len(stream) - begin), dtype="float32", always_2d=True)
    if len(samples) < sr:
        raise ValueError("at least one second of source audio is required")
    samples = samples[:, [c - 1 for c in selected]]
    if not np.isfinite(samples).all():
        raise ValueError("source contains non-finite samples")
    mono = samples.mean(axis=1)
    notes = []
    if samples.shape[1] == 2 and np.mean(mono ** 2) < 0.05 * np.mean(samples ** 2):
        mono = samples[:, int(np.argmax(np.mean(samples ** 2, axis=0)))]
        notes.append("Stereo cancellation detected; the louder selected channel was used for model input.")
    peak = float(np.max(np.abs(samples)))
    rms = float(np.sqrt(np.mean(samples ** 2)))
    out = resample(mono, sr, 16000).astype(np.float32)
    gain = 1.0
    if pcm16 and np.max(np.abs(out)) > 1 - 1/32768:
        gain = float((1 - 1/32768) / np.max(np.abs(out)))
        out *= gain
        notes.append("Model input was attenuated to avoid PCM clipping; source measurements are unchanged.")
    sf.write(destination, out, 16000, subtype="PCM_16" if pcm16 else "FLOAT")
    return {"source": str(source), "start_s": begin / sr, "end_s": (begin + len(samples)) / sr,
            "seconds": len(samples) / sr, "source_sample_rate": sr, "channels": selected,
            "model_input_sample_rate": 16000, "model_input_channels": 1,
            "model_input_subtype": "PCM_16" if pcm16 else "FLOAT", "model_input_gain": gain,
            "excerpt_sha256": hashlib.sha256(Path(destination).read_bytes()).hexdigest(),
            "measured": {"sample_peak_dbfs": round(20 * math.log10(max(peak, 1e-6)), 2),
                         "rms_dbfs": round(20 * math.log10(max(rms, 1e-6)), 2),
                         "clipped_sample_fraction": float(np.mean(np.abs(samples) >= 1.0))},
            "silent": bool(np.max(np.abs(out)) < 1e-6), "notes": notes}


def run_process(command, request, cwd, log, cancel, deadline, progress, env):
    check(cancel)
    messages = queue.Queue(maxsize=32)
    overflow = threading.Event()
    with log.open("wb") as errors:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors,
                                   env=env, cwd=cwd, start_new_session=True)
        def drain():
            try:
                while line := process.stdout.readline(MAX_LINE + 1):
                    if len(line) > MAX_LINE:
                        overflow.set(); break
                    try:
                        messages.put_nowait(line)
                    except queue.Full:
                        overflow.set(); break
            finally:
                process.stdout.close()
        reader = threading.Thread(target=drain, daemon=True)
        reader.start()
        try:
            with contextlib.suppress(BrokenPipeError), process.stdin as pipe:     # it may have ended already: what it said comes out below
                pipe.write(json.dumps(request).encode())
            result = None
            while process.poll() is None or reader.is_alive() or not messages.empty():
                check(cancel)
                if time.monotonic() >= deadline:
                    raise RuntimeError("audio analysis timed out")
                if overflow.is_set():
                    raise RuntimeError("listener exceeded its response limit")
                try:
                    line = messages.get(timeout=0.1)
                except queue.Empty:
                    continue
                try:
                    event = json.loads(line)
                except (ValueError, UnicodeError) as error:
                    raise RuntimeError("invalid listener response") from error
                if not isinstance(event, dict):
                    raise RuntimeError("invalid listener response")
                if event.get("type") == "progress":
                    progress(str(event.get("message", "Listening"))[:200])
                elif event.get("type") == "error":
                    raise RuntimeError(str(event.get("message", "listener failed"))[:1000])
                elif event.get("type") == "result" and result is None:
                    result = {k: v for k, v in event.items() if k != "type"}
                else:
                    raise RuntimeError("unexpected or duplicate listener response")
            if overflow.is_set() or process.returncode != 0 or not result:
                said = log.read_text(errors="replace").strip().splitlines()
                raise RuntimeError(f"listener failed (exit {process.returncode}){': ' + said[-1][:300] if said else ''}; see {log}")
            return result
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill(); process.wait(timeout=3)
            reader.join(timeout=1)


def listen(home, source, report_dir, *, start_s=0.0, seconds=15.0, question=DEFAULT_QUESTION,
           channels=None, max_tokens=None, timeout_seconds=300.0, cancel=None, progress=lambda s: None,
           model=None, system=None, schema=None):
    """Have a model describe a stretch of a recording, and keep the excerpt and the review. With a `schema` (and the `system` text
    that goes with it, both from hearing.py) the review holds the parsed `answer` beside the raw text; it is None, and the review
    not usable, when the text did not fit, and for silence, about which nobody is asked."""
    max_tokens, model = validate_options(start_s, seconds, question, max_tokens, timeout_seconds, model, system, schema)
    check(cancel)
    gemini.api_key(home)
    directory = Path(report_dir) / ("listen-" + time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6])
    directory.mkdir(parents=True)
    excerpt = directory / "excerpt.wav"
    evidence = prepare_excerpt(source, excerpt, start_s, seconds, channels, pcm16=True)
    check(cancel)
    started = time.monotonic()
    deadline = started + timeout_seconds
    if evidence["silent"]:
        result = {"observations": "The selected excerpt is digitally silent or below -120 dBFS.",
                  "assessment": "Measured silence; the audio model was not invoked.", "model_invoked": False,
                  "usable": not schema, **({"answer": None} if schema else {})}
    else:
        progress(f"Sending the selected excerpt to Google ({model})")
        request = {"home": str(home), "audio_path": str(excerpt), "question": question.strip(),
                   "model": model, "max_tokens": max_tokens, "timeout_seconds": timeout_seconds, "system": system, "schema": schema}
        result = run_process([sys.executable, "-X", "utf8", "-m", "op_bridge.gemini"], request,
                             directory, directory / "runtime.log", cancel, deadline, progress,
                             dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        if result.get("model_id") != model or not isinstance(result.get("observations"), str):
            raise RuntimeError("Gemini adapter returned an invalid result")
        result.update(model_invoked=True, cloud_upload=True)
    check(cancel)
    result.update(backend="gemini", question=question.strip(), **({"system": system} if system else {}), max_tokens=max_tokens,
                  cloud_upload=bool(result.get("cloud_upload", False)),
                  evidence=evidence, elapsed_seconds=round(time.monotonic() - started, 3))
    report = directory / "review.json"
    result["report"] = str(report)
    report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result
