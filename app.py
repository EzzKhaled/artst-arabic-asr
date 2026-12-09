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


# --------------------------------------------------------------------------------------
# Model (same logic as the infer_onnx.py written by the notebook: greedy decoding)
# --------------------------------------------------------------------------------------
class OnnxASR:
    def __init__(self, folder, int8=False, threads=None):
        from transformers import SpeechT5Processor

        sfx = ".int8.onnx" if int8 else ".onnx"
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads or os.cpu_count() or 4
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        prov = ["CPUExecutionProvider"]
        self.enc = ort.InferenceSession(os.path.join(folder, "encoder" + sfx), so, providers=prov)
        self.dec = ort.InferenceSession(os.path.join(folder, "decoder" + sfx), so, providers=prov)
        self.proc = SpeechT5Processor.from_pretrained(folder)
        with open(os.path.join(folder, "onnx_config.json"), encoding="utf-8") as f:
            self.cfg = json.load(f)

    def transcribe(self, wav):
        """wav: 1-D float32 numpy array, 16 kHz mono."""
        x = self.proc.feature_extractor(wav, sampling_rate=SR, return_tensors="np")["input_values"].astype(np.float32)
        h = self.enc.run(None, {"input_values": x})[0]
        start, eos = self.cfg["decoder_start_token_id"], self.cfg["eos_token_id"]
        ids = [start]
        for _ in range(self.cfg["max_length"] - 1):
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
def build_ui(asr):
    import gradio as gr

    def run(audio_path):
        if audio_path is None:
            return "Please record or upload audio first.", ""
        try:
            wav = load_audio(audio_path)
        except Exception as e:
            return f"Could not read the audio file: {e}", ""
        if wav.size < int(SR * MIN_SECONDS):
            return "The audio is too short.", ""
        note = ""
        if wav.size > SR * MAX_SECONDS:
            wav = wav[: SR * MAX_SECONDS]
            note = f" (only the first {MAX_SECONDS} s were used)"
        t0 = time.time()
        text = asr.transcribe(wav)
        dt = time.time() - t0
        dur = wav.size / SR
        return text, f"{dt:.2f}s for {dur:.1f}s of audio (RTF {dt / dur:.2f}){note}"

    with gr.Blocks(title="Arabic ASR - ArTST") as demo:
        gr.Markdown(
            "# Arabic Speech Recognition - ArTST (fine-tuned)\n"
            "Record with the microphone or upload an audio file (max 30 s). "
            "Runs locally on CPU through ONNX Runtime."
        )
        audio = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Arabic speech")
        btn = gr.Button("Transcribe", variant="primary")
        try:
            out = gr.Textbox(label="Transcription", lines=5, rtl=True)
        except TypeError:  # very old gradio without rtl
            out = gr.Textbox(label="Transcription", lines=5)
        info = gr.Textbox(label="Speed", lines=1)
        btn.click(run, audio, [out, info])
        audio.stop_recording(run, audio, [out, info])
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
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="also create a temporary public gradio link")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()

    folder = find_onnx_dir(a.onnx_dir)
    print("Loading ONNX models from:", folder)
    asr = OnnxASR(folder, int8=a.int8)
    print("Ready.")
    demo = build_ui(asr)
    demo.queue().launch(server_name=a.host, server_port=a.port, share=a.share, inbrowser=not a.no_browser)


if __name__ == "__main__":
    main()
