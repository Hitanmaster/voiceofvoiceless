"""
colab_app.py — Google Colab entrypoint for SignLanguageAI ("Voice of the Voiceless").

Everything the laptop version does in app.py happens here too, but on the Colab
machine instead of your PC:

    Browser  (upload a clip, or record with the laptop webcam)
      |  ^
      v  |   Gradio tunnel  ->  https://xxxx.gradio.live
    Colab runtime
      MediaPipe Holistic  ->  253-dim frame features  ->  45-frame buffer
      -> (20, 506) sequence  ->  BiLSTM + Attention  ->  words
      ->  annotated .mp4  +  gTTS speech  ->  back to the browser

The model, feature extractor, buffer and thresholds are the SAME code the local
app uses (unified_detector.RealTimeSignDetector, feature_utils, model.py,
record_my_signs). Only these four things differ, all forced by Colab:

  1. launch(): Colab has no port your browser can reach, so share=True opens a
     public tunnel to this runtime.
  2. Speech: pyttsx3 speaks through a local sound card, which a Colab server
     does not have, so the recognised words are rendered with gTTS to an MP3
     and played by the browser instead.
  3. Live webcam capture (cv2.VideoCapture(0)) cannot happen on a server, so the
     clip is recorded in the browser and processed server-side — the same
     "Record My Signs" flow, only the frame source moves.
  4. Recordings default to <repo>/my_recordings. Point SLAI_RECORDINGS_DIR at a
     Drive folder so a runtime disconnect does not lose the clips.

Inside Colab (see colab/SignLanguageAI_Colab.ipynb):
    import colab_app; colab_app.launch_app()

As a plain script on any Linux box:
    python colab_app.py

Environment variables:
    SLAI_RECORDINGS_DIR   where validated clips + manifest.csv are written
    SLAI_SHARE            1 (default) = create a *.gradio.live link, 0 = local only
    SLAI_PORT             server port (default 7860)
    SLAI_AUDIO_DIR        scratch folder for generated MP3s (default /tmp/slai_speech)
    SLAI_TTS_LANG         gTTS language (default "en"; "hi" for Hindi)
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
RECORDINGS_DIR = Path(os.environ.get("SLAI_RECORDINGS_DIR") or (ROOT / "my_recordings"))
AUDIO_DIR = Path(os.environ.get("SLAI_AUDIO_DIR") or (Path(os.environ.get("TMPDIR") or "/tmp") / "slai_speech"))
TTS_LANG = os.environ.get("SLAI_TTS_LANG", "en")

# app.py writes its annotated video at 20 FPS; keep the two identical.
ANNOTATED_FPS = 20.0

_detector = None


# ── detector (loaded once, shared by both tabs) ───────────────────────────────
class SilentTTS:
    """Stand-in for unified_detector.AsyncTTS: a Colab server has no speaker."""

    is_busy = False

    def speak(self, text):
        return None


def get_detector():
    """Load RealTimeSignDetector with the Colab speech engine swapped in."""
    global _detector
    if _detector is None:
        from unified_detector import RealTimeSignDetector

        _detector = RealTimeSignDetector()
        _detector.tts = SilentTTS()
    return _detector


def model_info():
    """Human-readable description of the active checkpoint (for the UI/logs)."""
    det = get_detector()
    return (
        f"{Path(det.model_path).name} | v{det.feature_version} ({det.active_config.get('feature')}) | "
        f"input_dim={det.feature_dim} | seq_len={det.seq_len} | classes={len(det.classes)} | "
        f"device={det.device}"
    )


# ── speech (gTTS instead of pyttsx3) ─────────────────────────────────────────
def speak_to_mp3(text, out_dir=None):
    """Render recognised words to an MP3 the browser can play. None on failure."""
    words = " ".join(str(text or "").replace("_", " ").split())
    if not words or words.lower().startswith("no clear sign"):
        return None
    try:
        from gtts import gTTS
    except ImportError:
        print("[colab_app] gTTS is not installed — speech skipped, text still returned.")
        return None

    target = Path(out_dir or AUDIO_DIR)
    target.mkdir(parents=True, exist_ok=True)
    path = target / f"speech_{int(time.time() * 1000)}.mp3"
    try:
        gTTS(text=words, lang=TTS_LANG).save(str(path))
    except Exception as exc:  # offline / quota: text output is still valid
        print(f"[colab_app] gTTS failed ({exc}) — text still returned.")
        return None
    return str(path)


# ── Tab 1: translate a whole video on the server ─────────────────────────────
def translate_video_file(video_path, out_dir=None, speak=True):
    """
    Mirror of app.py's predict_video(), plus the spoken MP3.

    Runs frame-by-frame through the same rolling buffer / model / TTS state as
    the live detector, then joins the committed signs into one sentence.

    Returns (annotated_video_path, sentence_text, audio_path_or_None).
    """
    det = get_detector()
    if not video_path:
        return None, "No video provided", None

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None, "Could not open the uploaded video.", None

    det.sequence_buffer.clear()
    det.prediction_history.clear()
    det.sentence.clear()
    det.last_predicted_sign = None

    target = Path(out_dir or (Path(os.environ.get("TMPDIR") or "/tmp") / "slai_videos"))
    target.mkdir(parents=True, exist_ok=True)
    out_path = target / f"annotated_{int(time.time() * 1000)}.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = None
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if getattr(det, "is_v3", False):
            # v3 (Vāksetu) features expect a mirrored view, exactly like app.py
            frame = cv2.flip(frame, 1)
        annotated = det.process_frame(frame)
        if writer is None:
            h, w, _ = frame.shape
            writer = cv2.VideoWriter(str(out_path), fourcc, ANNOTATED_FPS, (w, h))
        writer.write(annotated)

    cap.release()
    if writer is not None:
        writer.release()

    sentence = " ".join(det.sentence) if det.sentence else "No clear sign sequence recognized."
    audio = speak_to_mp3(sentence) if (speak and det.sentence) else None
    return (str(out_path) if writer is not None else None), sentence, audio


def _translate_handler(video_path):
    video, sentence, audio = translate_video_file(video_path)
    return video, sentence, audio


# ── Tab 2: validate & save a recorded/uploaded clip ──────────────────────────
def save_recorded_clip(video_path, sign_label, signer_name, lighting, distance, background, mirror_frame):
    """Same validation + saving as app.py, writing into RECORDINGS_DIR."""
    from record_my_signs import format_clip_progress, process_video_clip

    accepted, message, preview_path = process_video_clip(
        video_path=video_path,
        sign=sign_label,
        signer=signer_name,
        lighting=lighting,
        distance=distance,
        background=background,
        mirror=bool(mirror_frame),
        output_dir=str(RECORDINGS_DIR),
    )
    prefix = "✅ " if accepted else "❌ "
    return preview_path, prefix + message, format_clip_progress(str(RECORDINGS_DIR))


# ── Gradio UI (same tabs as app.py) ──────────────────────────────────────────
def _gradio_major():
    import gradio as gr
    try:
        return int(str(gr.__version__).split(".")[0])
    except ValueError:
        return 4


def _theme():
    """Same look as app.py; Gradio 6 wants the theme at launch() instead."""
    import gradio as gr
    try:
        return gr.themes.Soft(primary_hue="blue", neutral_hue="slate")
    except Exception:
        return None


def build_demo():
    """Build the Gradio Blocks used by app.py, adapted for the Colab server."""
    import gradio as gr
    from record_my_signs import STARTER_SIGNS, format_clip_progress

    det = get_detector()
    progress_md = format_clip_progress(str(RECORDINGS_DIR))

    # Gradio >= 6 moved theme/analytics out of the Blocks constructor.
    blocks_kwargs = {} if _gradio_major() >= 6 else {"theme": _theme()}

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.Markdown(
            f"""
            # 🤟 SignLanguageAI — Voice of the Voiceless (Colab server)
            ### Real-Time Indian Sign Language (ISL) to Speech System
            *BiLSTM + Self-Attention Neural Network (Normalized Holistic Features, 60/20-Frame Rolling Window)*

            **All processing runs on this Colab runtime:** MediaPipe Holistic landmark
            extraction, the feature buffer, model inference, video rendering and speech —
            your browser only sends the clip and shows the result.
            Recordings are saved to `{RECORDINGS_DIR}`.
            """
        )

        with gr.Tab("📹 Video File Translation"):
            with gr.Row():
                with gr.Column():
                    video_input = gr.Video(label="Upload ISL Video (.mp4)")
                    btn_process = gr.Button("Translate Sign Video", variant="primary")
                with gr.Column():
                    video_output = gr.Video(label="Annotated Video with Landmark Tracking")
                    sentence_output = gr.Textbox(label="Recognized Sentence / Sign", interactive=False)
                    audio_output = gr.Audio(
                        label="Spoken Output (gTTS, generated on the Colab server)",
                        type="filepath",
                    )

            btn_process.click(
                _translate_handler,
                inputs=[video_input],
                outputs=[video_output, sentence_output, audio_output],
            )

        with gr.Tab("🎥 Record My Signs"):
            gr.Markdown(
                """
                Record ~1.5 second clips in the browser (the webcam is yours, the processing is
                Colab's) in v3/v4 format (`(45, 253)` base features).
                **Tips:** Keep both hands inside the frame, vary lighting/distance, and record `idle`
                clips with resting/natural hands.
                """
            )
            with gr.Row():
                with gr.Column():
                    rec_sign = gr.Dropdown(
                        choices=STARTER_SIGNS,
                        value="hello",
                        allow_custom_value=True,
                        label="Sign Label (select or type new)",
                    )
                    rec_signer = gr.Textbox(
                        label="Signer Name",
                        value="default",
                        placeholder="e.g. hitan, teammate1",
                    )
                    with gr.Row():
                        rec_lighting = gr.Dropdown(
                            choices=["normal", "bright", "dim"],
                            value="normal",
                            label="Lighting",
                        )
                        rec_distance = gr.Dropdown(
                            choices=["50cm", "60cm", "70cm"],
                            value="60cm",
                            label="Distance",
                        )
                        rec_background = gr.Dropdown(
                            choices=["normal", "plain"],
                            value="normal",
                            label="Background",
                        )
                    rec_mirror = gr.Checkbox(
                        value=True,
                        label="Mirror Frame (required for v3 webcam/unmirrored video)",
                    )
                    rec_video_in = gr.Video(
                        sources=["webcam", "upload"],
                        format="mp4",
                        label="Record Webcam or Upload Clip (~1.5s)",
                    )
                    btn_save_clip = gr.Button("Validate & Save Clip", variant="primary")
                with gr.Column():
                    rec_preview = gr.Video(label="Landmark Tracking Preview")
                    rec_status = gr.Textbox(label="Validation & Save Status", interactive=False)
                    with gr.Accordion("Recorded Clip Progress", open=False):
                        rec_progress = gr.Markdown(value=progress_md)
                        btn_refresh_progress = gr.Button("Refresh Counts", size="sm")

            btn_save_clip.click(
                save_recorded_clip,
                inputs=[
                    rec_video_in,
                    rec_sign,
                    rec_signer,
                    rec_lighting,
                    rec_distance,
                    rec_background,
                    rec_mirror,
                ],
                outputs=[rec_preview, rec_status, rec_progress],
            )
            btn_refresh_progress.click(
                lambda: format_clip_progress(str(RECORDINGS_DIR)),
                inputs=[],
                outputs=[rec_progress],
            )

        with gr.Tab("📚 Supported Vocabulary"):
            gr.Markdown(f"### Currently Trained on {len(det.classes)} Classes:")
            with gr.Row():
                classes_display = ", ".join([f"`{c}`" for c in det.classes if c.lower() != "idle"])
                gr.Markdown(classes_display)

        with gr.Tab("🧠 Architecture & Specs"):
            gr.Markdown(
                f"""
                - **Active checkpoint:** `{Path(det.model_path).name}` (v{det.feature_version}, {det.active_config.get('feature')})
                - **Input Vector:** v3: 506 features per frame (Vāksetu format: wrist-centred + face-relative hands, proximity, velocities), 20 frames; v2: 150-dim normalized keypoints over 60 frames; legacy v1: 138 raw.
                - **Temporal Length:** v3 samples 20 frames from a ~1.5 s window; v2 uses 60 frames (~2.0 s at 30 FPS).
                - **Architecture:** 2-Layer Bidirectional LSTM + Self-Attention + Dense Classifier.
                - **Device:** `{det.device}` (enable `Runtime ▸ Change runtime type ▸ T4 GPU` to use CUDA).
                - **Speech:** gTTS → MP3 played in your browser (`pyttsx3` needs a local sound card).
                """
            )

    return demo


def launch_app(share=None, port=None):
    """Serve the app from this machine and open a public tunnel (share=True)."""
    demo = build_demo()
    kwargs = dict(
        server_name="0.0.0.0",
        server_port=int(port or os.environ.get("SLAI_PORT", 7860)),
        share=bool(int(os.environ.get("SLAI_SHARE", "1"))) if share is None else bool(share),
        debug=True,
        inline=True,
    )
    if _gradio_major() >= 6:
        theme = _theme()
        if theme is not None:
            kwargs["theme"] = theme
    print(f"[colab_app] recordings -> {RECORDINGS_DIR}")
    print(f"[colab_app] model      -> {model_info()}")
    try:
        return demo.launch(**kwargs)
    except TypeError:
        # a Gradio build without the `inline` / `theme` launch kwargs
        kwargs.pop("inline", None)
        kwargs.pop("theme", None)
        return demo.launch(**kwargs)


if __name__ == "__main__":
    launch_app()
