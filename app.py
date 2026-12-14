#!/usr/bin/env python3
"""
Arabic ASR local demo - Paper 3: ArTST (Toyin et al., ArabicNLP 2023), fine-tuned on Common Voice Arabic.

Runs fully offline from the exported ONNX files (no PyTorch, no GPU, no Colab).

Folder layout expected (this is what the notebook's ONNX export cell produced):
    onnx/
        encoder.onnx, decoder.onnx, onnx_config.json
        preprocessor_config.json, tokenizer_config.json, spm_char.model, special_tokens_map.json, ...

Usage:
    pip install -r requirements.txt
    python app.py                         # looks for ./onnx next to this file
    python app.py --onnx-dir D:/models/onnx
    python app.py --int8                  # only if you exported encoder.int8.onnx / decoder.int8.onnx
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import onnxruntime as ort

SR = 16000
MAX_SECONDS = 30          # same limit as the notebook demo
MIN_SECONDS = 0.3
HERE = os.path.dirname(os.path.abspath(__file__))
AUTHOR = "Ezz"            # shown at the bottom-left of the page


# --------------------------------------------------------------------------------------
# Model (same logic as the infer_onnx.py written by the notebook: greedy decoding)
# --------------------------------------------------------------------------------------
def default_threads():
    """Physical cores usually beat logical (hyper-threaded) cores for ONNX Runtime."""
    try:
        import psutil

        n = psutil.cpu_count(logical=False)
        if n:
            return n
    except Exception:
        pass
    n = os.cpu_count() or 4
    return n // 2 if n > 4 else n


def trim_silence(wav, margin=0.25, rel_db=-35.0):
    """Cut leading/trailing silence (keeps a safety margin). Shorter input = faster encoder."""
    frame = int(SR * 0.02)
    n = wav.size // frame
    if n < 5:
        return wav
    rms = np.sqrt((wav[: n * frame].reshape(n, frame) ** 2).mean(axis=1)) + 1e-10
    thr = max(rms.max() * 10 ** (rel_db / 20), 1e-4)
    voiced = np.where(rms > thr)[0]
    if voiced.size == 0:
        return wav
    m = int(margin * SR)
    a = max(0, voiced[0] * frame - m)
    b = min(wav.size, (voiced[-1] + 1) * frame + m)
    out = wav[a:b]
    return out if out.size >= int(SR * MIN_SECONDS) else wav


class OnnxASR:
    def __init__(self, folder, int8=False, threads=None):
        from transformers import SpeechT5Processor

        sfx = ".int8.onnx" if int8 else ".onnx"
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads or default_threads()
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        prov = ["CPUExecutionProvider"]
        self.enc = ort.InferenceSession(os.path.join(folder, "encoder" + sfx), so, providers=prov)
        self.dec = ort.InferenceSession(os.path.join(folder, "decoder" + sfx), so, providers=prov)
        self.proc = SpeechT5Processor.from_pretrained(folder)
        with open(os.path.join(folder, "onnx_config.json"), encoding="utf-8") as f:
            self.cfg = json.load(f)
        self._warmup()

    def _warmup(self):
        """First ONNX run is slow (graph setup). Pay that cost at startup, not on the first click."""
        try:
            x = np.zeros((1, SR), dtype=np.float32)
            h = self.enc.run(None, {"input_values": x})[0]
            ids = np.array([[self.cfg["decoder_start_token_id"]]], dtype=np.int64)
            self.dec.run(None, {"decoder_input_ids": ids, "encoder_hidden_states": h})
        except Exception:
            pass

    def transcribe(self, wav):
        """wav: 1-D float32 numpy array, 16 kHz mono."""
        x = self.proc.feature_extractor(wav, sampling_rate=SR, return_tensors="np")["input_values"].astype(np.float32)
        h = self.enc.run(None, {"input_values": x})[0]
        start, eos = self.cfg["decoder_start_token_id"], self.cfg["eos_token_id"]
        ids = [start]
        # no speech needs 30+ characters per second: stops runaway loops from decoding to max_length
        max_steps = min(self.cfg["max_length"] - 1, int(wav.size / SR * 30) + 20)
        for _ in range(max_steps):
            lg = self.dec.run(
                None,
                {"decoder_input_ids": np.array([ids], dtype=np.int64), "encoder_hidden_states": h},
            )[0]
            nxt = int(lg[0, -1].argmax())
            ids.append(nxt)
            if nxt == eos:
                break
        return self.proc.tokenizer.decode(ids, skip_special_tokens=True).strip()


# --------------------------------------------------------------------------------------
# Audio
# --------------------------------------------------------------------------------------
def load_audio(path):
    """Any audio file -> mono float32 at 16 kHz."""
    try:
        import soundfile as sf

        wav, sr = sf.read(path, dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != SR:
            import librosa

            wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
    except Exception:  # e.g. mp3 / m4a that soundfile cannot read
        import librosa

        wav, _ = librosa.load(path, sr=SR, mono=True)
    return np.ascontiguousarray(wav, dtype=np.float32)


# --------------------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------------------
CSS = """
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

:root {
    --ink: #0f2a33;
    --teal: #0e7c86;
    --teal-dark: #0a5f67;
    --mist: #eef3f4;
    --line: #d5e0e3;
    --muted: #5b7078;
    --amber: #e0a526;
}
.gradio-container {
    max-width: 1080px !important;
    margin: 0 auto !important;
    font-family: 'IBM Plex Sans', 'Segoe UI', system-ui, sans-serif !important;
    background: #fff !important;
}
body { background: var(--mist) !important; }

/* ---------- header ---------- */
#hero {
    background: var(--ink);
    color: #fff;
    border-radius: 14px;
    padding: 28px 32px 26px;
    margin-bottom: 18px;
    border-bottom: 4px solid var(--amber);
}
#hero h1 {
    margin: 0 0 6px;
    font-size: 1.85rem;
    font-weight: 600;
    letter-spacing: -0.01em;
    color: #fff;
}
#hero p {
    margin: 0 0 16px;
    color: #b9cdd2;
    font-size: 1rem;
    max-width: 62ch;
    line-height: 1.5;
}
#hero .chips { display: flex; flex-wrap: wrap; gap: 8px; }
#hero .chip {
    font-size: 0.8rem;
    padding: 4px 12px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.09);
    border: 1px solid rgba(255, 255, 255, 0.18);
    color: #e3eef0;
}

/* ---------- panels ---------- */
.panel {
    border: 1px solid var(--line) !important;
    border-radius: 12px !important;
    background: #fff !important;
    padding: 18px !important;
}
.panel-title {
    font-size: 1.05rem;
    font-weight: 600;
    color: var(--ink);
    margin: 0 0 2px;
}
.panel-hint {
    font-size: 0.9rem;
    color: var(--muted);
    margin: 0 0 12px;
}

/* ---------- buttons ---------- */
#go-btn {
    background: var(--teal) !important;
    border: none !important;
    color: #fff !important;
    font-weight: 600 !important;
    border-radius: 10px !important;
    min-height: 46px;
}
#go-btn:hover { background: var(--teal-dark) !important; }
#clear-btn {
    border-radius: 10px !important;
    min-height: 46px;
    border: 1px solid var(--line) !important;
    background: #fff !important;
    color: var(--ink) !important;
}
button:focus-visible, textarea:focus-visible {
    outline: 3px solid var(--amber) !important;
    outline-offset: 2px;
}

/* ---------- transcript ---------- */
#transcript textarea {
    font-family: 'IBM Plex Sans Arabic', 'Segoe UI', Tahoma, sans-serif !important;
    font-size: 1.45rem !important;
    line-height: 2 !important;
    color: var(--ink) !important;
    background: var(--mist) !important;
    border-radius: 10px !important;
}

/* ---------- stats ---------- */
.stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 4px; }
.stat {
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 10px 14px;
    background: #fff;
}
.stat .v { font-size: 1.35rem; font-weight: 600; color: var(--ink); }
.stat .l { font-size: 0.8rem; color: var(--muted); margin-top: 2px; }
.stat.good .v { color: var(--teal-dark); }
.notice {
    border-left: 4px solid var(--amber);
    background: #fff8e6;
    color: #5c4300;
    padding: 10px 14px;
    border-radius: 6px;
    font-size: 0.92rem;
    margin-top: 8px;
}
.notice.err { border-left-color: #c0392b; background: #fdecea; color: #7a1f16; }

/* ---------- footer ---------- */
#foot {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
    text-align: left;
    color: var(--muted);
    font-size: 0.85rem;
    margin-top: 18px;
    padding: 14px 4px 6px;
    border-top: 1px solid var(--line);
}
#foot .by { font-weight: 600; color: var(--ink); font-size: 0.95rem; }
#foot .about { text-align: right; }

@media (max-width: 720px) {
    .stats { grid-template-columns: 1fr; }
    #hero { padding: 22px 20px; }
    #foot { flex-direction: column; align-items: flex-start; gap: 4px; }
    #foot .about { text-align: left; }
}
@media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; } }
"""

FORCE_LIGHT_JS = "() => { document.body.classList.remove('dark'); }"


def stats_html(dur=None, dt=None, note="", message="", error=False):
    """Three readouts (audio length, processing time, real-time factor) or a notice."""
    if message:
        cls = "notice err" if error else "notice"
        return f'<div class="{cls}">{message}</div>'
    if dur is None:
        dur_s = dt_s = rtf_s = "-"
        good = ""
    else:
        rtf = dt / dur
        dur_s, dt_s, rtf_s = f"{dur:.1f} s", f"{dt:.2f} s", f"{rtf:.2f}x"
        good = " good" if rtf < 1 else ""
    html = (
        '<div class="stats">'
        f'<div class="stat"><div class="v">{dur_s}</div><div class="l">Audio length</div></div>'
        f'<div class="stat"><div class="v">{dt_s}</div><div class="l">Processing time</div></div>'
        f'<div class="stat{good}"><div class="v">{rtf_s}</div><div class="l">Real-time factor (below 1 is faster than real time)</div></div>'
        "</div>"
    )
    if note:
        html += f'<div class="notice">{note}</div>'
    return html


def build_ui(asr, int8=False):
    import gradio as gr

    cache = {}

    def _run(audio_path, auto):
        if audio_path is None:
            if auto:  # audio was just cleared: leave the screen alone
                return gr.update(), gr.update()
            return "", stats_html(message="No audio yet. Record with the microphone or upload a file, then select Transcribe.")
        try:
            key = (audio_path, os.path.getmtime(audio_path))
        except OSError:
            key = None
        if key is not None and key in cache:  # same recording again: instant
            return cache[key]
        try:
            wav = load_audio(audio_path)
        except Exception as e:
            return "", stats_html(message=f"Could not read the audio file: {e}", error=True)
        if wav.size < int(SR * MIN_SECONDS):
            return "", stats_html(message=f"The audio is too short. Use at least {MIN_SECONDS} seconds of speech.", error=True)
        note = ""
        if wav.size > SR * MAX_SECONDS:
            wav = wav[: SR * MAX_SECONDS]
            note = f"Audio was longer than {MAX_SECONDS} s, so only the first {MAX_SECONDS} s were transcribed."
        dur = wav.size / SR
        t0 = time.time()
        try:
            text = asr.transcribe(trim_silence(wav))
        except Exception as e:
            return "", stats_html(message=f"Transcription failed: {e}", error=True)
        dt = time.time() - t0
        result = (text, stats_html(dur=dur, dt=dt, note=note))
        if key is not None:
            cache.clear()
            cache[key] = result
        return result

    def run(audio_path):
        return _run(audio_path, auto=False)

    def auto_run(audio_path):
        return _run(audio_path, auto=True)

    def clear():
        return None, "", stats_html()

    precision = "INT8" if int8 else "FP32"
    chips = "".join(
        f'<span class="chip">{c}</span>'
        for c in ("ArTST fine-tuned on Common Voice Arabic", "ONNX Runtime on CPU", precision, "16 kHz mono", f"Up to {MAX_SECONDS} s")
    )

    style = dict(css=CSS, js=FORCE_LIGHT_JS)
    try:
        style["theme"] = gr.themes.Base(primary_hue="teal", neutral_hue="slate", radius_size="lg")
    except Exception:
        pass
    # Gradio 6 moved css/theme/js from Blocks() to launch(); older versions still take them in Blocks().
    new_api = int(gr.__version__.split(".")[0]) >= 6
    demo_ctx = gr.Blocks(title="Arabic Speech Recognition - ArTST") if new_api else gr.Blocks(title="Arabic Speech Recognition - ArTST", **style)

    with demo_ctx as demo:
        gr.HTML(
            '<div id="hero">'
            "<h1>Arabic Speech Recognition</h1>"
            "<p>Turn Arabic speech into text. Everything runs on this computer, "
            "so your audio is not sent to an online service.</p>"
            f'<div class="chips">{chips}</div>'
            "</div>"
        )

        with gr.Row(equal_height=False):
            with gr.Column(scale=5, elem_classes="panel"):
                gr.HTML('<p class="panel-title">Your audio</p><p class="panel-hint">Record with the microphone or upload a file.</p>')
                audio = gr.Audio(sources=["microphone", "upload"], type="filepath", show_label=False)
                with gr.Row():
                    btn = gr.Button("Transcribe", elem_id="go-btn", scale=3)
                    clr = gr.Button("Clear", elem_id="clear-btn", scale=1)

            with gr.Column(scale=6, elem_classes="panel"):
                gr.HTML('<p class="panel-title">Transcription</p><p class="panel-hint">The text appears here, right to left.</p>')
                tb_kwargs = dict(label="Transcription", show_label=False, lines=6, elem_id="transcript",
                                 placeholder="...")
                out = None
                for extra in (
                    {"rtl": True, "show_copy_button": True},
                    {"rtl": True, "buttons": ["copy"]},
                    {"rtl": True},
                    {},
                ):
                    try:
                        out = gr.Textbox(**tb_kwargs, **extra)
                        break
                    except TypeError:
                        continue
                info = gr.HTML(stats_html())

        gr.HTML(
            '<div id="foot">'
            f'<span class="by">{AUTHOR}</span>'
            '<span class="about">Model: ArTST (Toyin et al., ArabicNLP 2023), fine-tuned on Common Voice Arabic. Greedy decoding.</span>'
            "</div>"
        )

        btn.click(run, audio, [out, info])
        audio.change(auto_run, audio, [out, info])
        clr.click(clear, None, [audio, out, info])
    demo._launch_style = style if new_api else {}
    return demo


def find_onnx_dir(arg):
    cands = [arg] if arg else [
        os.environ.get("ONNX_DIR"),
        os.path.join(HERE, "onnx"),
        os.path.join(os.getcwd(), "onnx"),
        HERE,
    ]
    for c in cands:
        if c and os.path.isfile(os.path.join(c, "encoder.onnx")) and os.path.isfile(os.path.join(c, "decoder.onnx")):
            return os.path.abspath(c)
    sys.exit(
        "Could not find encoder.onnx / decoder.onnx.\n"
        "Put the exported 'onnx' folder next to app.py or run:  python app.py --onnx-dir PATH_TO_ONNX_FOLDER"
    )


def main():
    ap = argparse.ArgumentParser(description="Local Arabic ASR demo (ArTST, ONNX)")
    ap.add_argument("--onnx-dir", default=None, help="folder with encoder.onnx, decoder.onnx, tokenizer files")
    ap.add_argument("--int8", action="store_true", help="use encoder.int8.onnx / decoder.int8.onnx")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads for ONNX Runtime (default: physical cores)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="also create a temporary public gradio link")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()

    folder = find_onnx_dir(a.onnx_dir)
    print("Loading ONNX models from:", folder)
    asr = OnnxASR(folder, int8=a.int8, threads=a.threads)
    print("Ready.")
    demo = build_ui(asr, int8=a.int8)
    demo.queue().launch(server_name=a.host, server_port=a.port, share=a.share, inbrowser=not a.no_browser,
                       **getattr(demo, "_launch_style", {}))


if __name__ == "__main__":
    main()
