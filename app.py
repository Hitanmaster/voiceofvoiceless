import argparse
import os
import json
import shutil
import socket
import subprocess
import threading
from pathlib import Path
import cv2
import numpy as np
import torch
import gradio as gr
from unified_detector import RealTimeSignDetector
from record_my_signs import STARTER_SIGNS, format_clip_progress, process_video_clip

# Initialize the detector and guard MediaPipe Holistic against concurrent frame calls
detector = RealTimeSignDetector()
detector_lock = threading.Lock()

WEBCAM_CONSTRAINTS = {"video": {"width": {"ideal": 640}, "height": {"ideal": 480}}}

WEBCAM_ENV_JS = """
() => {
  if (window.location.hostname === "0.0.0.0") {
    const target = window.location.href.replace("://0.0.0.0", "://localhost");
    window.location.replace(target);
    return;
  }

  const checkWebcamSupport = () => {
    const banner = document.getElementById("webcam-env-banner");
    if (!banner) return;

    const hasMedia = !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia);
    if (window.isSecureContext && hasMedia) {
      banner.innerHTML = "";
      return;
    }

    let reason = "";
    if (!window.isSecureContext) {
      reason = `This page is loaded over an insecure URL (<code>${window.location.origin}</code>). ` +
        `Browsers block webcam access unless the URL uses <b>HTTPS</b> or <b>http://127.0.0.1 / http://localhost</b>. ` +
        `On laptop, open <code>http://127.0.0.1:${window.location.port || 7860}</code>. ` +
        `On mobile, open the <code>https://*.gradio.live</code> share link or restart with <code>python app.py --https</code>.`;
    } else {
      reason = `<code>navigator.mediaDevices.getUserMedia</code> is unavailable in this browser. ` +
        `If you opened the share link inside WhatsApp, Telegram, or another in-app browser, ` +
        `tap the menu and choose <b>Open in Chrome</b> or <b>Open in Safari</b>.`;
    }

    banner.innerHTML = `
      <div style="margin:8px 0;padding:12px 16px;border-radius:8px;border:1px solid #f59e0b;background:#fffbeb;color:#92400e;font-size:14px;line-height:1.5;">
        <strong>⚠️ Webcam Access Unavailable Here:</strong> ${reason}
      </div>`;
  };

  checkWebcamSupport();
  setTimeout(checkWebcamSupport, 800);
}
"""


def _gradio_major():
    try:
        return int(str(gr.__version__).split(".")[0])
    except ValueError:
        return 4


def _get_lan_ip():
    """Best-effort LAN IP detection for printing mobile Wi-Fi URLs."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def _find_openssl():
    """Locate an openssl executable on PATH or standard Windows Git installs."""
    found = shutil.which("openssl")
    if found:
        return found
    for candidate in (
        Path(r"C:\Program Files\Git\usr\bin\openssl.exe"),
        Path(r"C:\Program Files\Git\mingw64\bin\openssl.exe"),
    ):
        if candidate.is_file():
            return str(candidate)
    return None


def _ensure_self_signed_cert(cert_dir: Path, lan_ip: str):
    """Create a local self-signed TLS cert+key for --https LAN webcam access."""
    cert_dir.mkdir(parents=True, exist_ok=True)
    cert_path = cert_dir / "local_cert.pem"
    key_path = cert_dir / "local_key.pem"
    san_conf = cert_dir / "local_san.cnf"
    if cert_path.is_file() and key_path.is_file():
        return str(cert_path), str(key_path)

    openssl_bin = _find_openssl()
    if not openssl_bin:
        raise RuntimeError(
            "Could not find 'openssl' to generate a self-signed certificate. "
            "Pass --ssl-cert and --ssl-key explicitly or install OpenSSL / Git for Windows."
        )

    san_lines = [
        "[req]",
        "default_bits = 2048",
        "prompt = no",
        "default_md = sha256",
        "x509_extensions = v3_req",
        "distinguished_name = dn",
        "[dn]",
        "CN = SignLanguageAI Local",
        "[v3_req]",
        f"subjectAltName = DNS:localhost,IP:127.0.0.1,IP:{lan_ip}" if lan_ip != "127.0.0.1" else "subjectAltName = DNS:localhost,IP:127.0.0.1",
    ]
    san_conf.write_text("\n".join(san_lines), encoding="utf-8")

    subprocess.run(
        [
            openssl_bin,
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(key_path),
            "-out",
            str(cert_path),
            "-days",
            "365",
            "-config",
            str(san_conf),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return str(cert_path), str(key_path)


def predict_live_frame(frame_rgb):
    """Process one live webcam frame from Gradio streaming and return annotated RGB + sentence."""
    if frame_rgb is None:
        return None, ""
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    with detector_lock:
        annotated_bgr = detector.process_frame(frame_bgr)
        sentence_text = " ".join(detector.sentence) if detector.sentence else "Perform a sign (~1.5s)..."
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    return annotated_rgb, sentence_text


def reset_live_detector():
    with detector_lock:
        detector.sequence_buffer.clear()
        detector.prediction_history.clear()
        detector.sentence.clear()
        detector.last_predicted_sign = None
    return "Buffer & sentence cleared."

def predict_video(video_path):
    if not video_path:
        return None, "No video provided"

    cap = cv2.VideoCapture(video_path)
    output_path = "output_annotated.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_writer = None

    with detector_lock:
        detector.sequence_buffer.clear()
        detector.prediction_history.clear()
        detector.sentence.clear()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if getattr(detector, "is_v3", False):
                frame = cv2.flip(frame, 1)   # v3 (Vāksetu) features expect a mirrored view, like the webcam
            annotated = detector.process_frame(frame)

            if out_writer is None:
                h, w, _ = frame.shape
                out_writer = cv2.VideoWriter(output_path, fourcc, 20.0, (w, h))

            out_writer.write(annotated)

        sentence_text = " ".join(detector.sentence) if detector.sentence else "No clear sign sequence recognized."

    cap.release()
    if out_writer:
        out_writer.release()

    return output_path, sentence_text


def record_and_save_clip(video_path, sign_label, signer_name, lighting, distance, background, mirror_frame):
    accepted, message, preview_path = process_video_clip(
        video_path=video_path,
        sign=sign_label,
        signer=signer_name,
        lighting=lighting,
        distance=distance,
        background=background,
        mirror=bool(mirror_frame),
    )
    prefix = "✅ " if accepted else "❌ "
    return preview_path, prefix + message, format_clip_progress()

_theme = gr.themes.Soft(primary_hue="blue", neutral_hue="slate")
_blocks_kwargs = {} if _gradio_major() >= 6 else {"theme": _theme}

with gr.Blocks(**_blocks_kwargs) as demo:
    gr.Markdown(
        """
        # 🤟 SignLanguageAI — Voice of the Voiceless
        ### Real-Time Indian Sign Language (ISL) to Speech System
        *BiLSTM + Self-Attention Neural Network (Normalized Holistic Features, 60-Frame Rolling Window)*
        """
    )
    gr.HTML('<div id="webcam-env-banner"></div>')

    with gr.Tab("🔴 Live Webcam Detection"):
        gr.Markdown(
            "Click the camera icon below to stream your webcam live with real-time landmark tracking and sign recognition."
        )
        with gr.Row():
            with gr.Column():
                live_cam = gr.Image(
                    sources=["webcam"],
                    streaming=True,
                    type="numpy",
                    webcam_options=gr.WebcamOptions(mirror=True, constraints=WEBCAM_CONSTRAINTS),
                    label="Live Webcam Input",
                )
            with gr.Column():
                live_out = gr.Image(type="numpy", label="Live Landmark Tracking & Prediction")
                live_sentence = gr.Textbox(label="Recognized Sentence", interactive=False)
                btn_live_clear = gr.Button("Clear Sentence / Reset Buffer")

        live_cam.stream(
            predict_live_frame,
            inputs=[live_cam],
            outputs=[live_out, live_sentence],
            stream_every=0.1,
        )
        btn_live_clear.click(reset_live_detector, inputs=[], outputs=[live_sentence])

    with gr.Tab("📹 Video File Translation"):
        with gr.Row():
            with gr.Column():
                video_input = gr.Video(label="Upload ISL Video (.mp4)")
                btn_process = gr.Button("Translate Sign Video", variant="primary")
            with gr.Column():
                video_output = gr.Video(label="Annotated Video with Landmark Tracking")
                sentence_output = gr.Textbox(label="Recognized Sentence / Sign", interactive=False)
                
        btn_process.click(predict_video, inputs=[video_input], outputs=[video_output, sentence_output])

    with gr.Tab("🎥 Record My Signs"):
        gr.Markdown(
            """
            Record ~1.5 second clips directly in v3/v4 format (`(45, 253)` base features).
            **Tips:** Keep both hands inside the frame, vary lighting/distance, and record `idle` clips with resting/natural hands.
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
                    include_audio=False,
                    webcam_options=gr.WebcamOptions(mirror=True, constraints=WEBCAM_CONSTRAINTS),
                    label="Record Webcam or Upload Clip (~1.5s)",
                )
                btn_save_clip = gr.Button("Validate & Save Clip", variant="primary")
            with gr.Column():
                rec_preview = gr.Video(label="Landmark Tracking Preview", format="mp4")
                rec_status = gr.Textbox(label="Validation & Save Status", interactive=False)
                with gr.Accordion("Recorded Clip Progress", open=False):
                    rec_progress = gr.Markdown(value=format_clip_progress())
                    btn_refresh_progress = gr.Button("Refresh Counts", size="sm")

        btn_save_clip.click(
            record_and_save_clip,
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
        btn_refresh_progress.click(format_clip_progress, inputs=[], outputs=[rec_progress])

    with gr.Tab("📚 Supported Vocabulary"):
        gr.Markdown(f"### Currently Trained on {len(detector.classes)} Classes:")
        with gr.Row():
            classes_display = ", ".join([f"`{c}`" for c in detector.classes if c.lower() != "idle"])
            gr.Markdown(classes_display)

    with gr.Tab("🧠 Architecture & Specs"):
        gr.Markdown(
            """
            - **Input Vector:** v3: 506 features per frame (Vāksetu format: wrist-centred + face-relative hands, proximity, velocities), 20 frames; v2: 150-dim normalized keypoints over 60 frames; legacy v1: 138 raw.
            - **Temporal Length:** v3 samples 20 frames from a ~1.5 s window; v2 uses 60 frames (~2.0 s at 30 FPS).
            - **Architecture:** 2-Layer Bidirectional LSTM + Self-Attention + Dense Classifier.
            - **Inference Latency:** < 15ms per frame on CPU / < 4ms on CUDA GPU.
            """
        )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SignLanguageAI Gradio Web UI")
    parser.add_argument(
        "--no-share",
        action="store_true",
        help="Disable Gradio HTTPS share link (note: mobile browsers require HTTPS for webcam).",
    )
    parser.add_argument(
        "--https",
        action="store_true",
        help="Serve local HTTPS with a self-signed cert on 0.0.0.0 for LAN mobile webcam access (disables Gradio share tunnel).",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Server bind address (default: 127.0.0.1 for HTTP so laptop webcam has a secure context, or 0.0.0.0 with --https).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("GRADIO_SERVER_PORT", 7860)),
        help="Server port (default: 7860).",
    )
    parser.add_argument("--ssl-cert", default=None, help="Path to TLS certificate PEM for --https.")
    parser.add_argument("--ssl-key", default=None, help="Path to TLS private key PEM for --https.")
    args = parser.parse_args()

    lan_ip = _get_lan_ip()
    use_https = bool(args.https or (args.ssl_cert and args.ssl_key))
    server_name = args.host or ("0.0.0.0" if use_https else "127.0.0.1")

    launch_kwargs = {
        "server_name": server_name,
        "server_port": args.port,
        "share": False if use_https else (not args.no_share),
        "js": WEBCAM_ENV_JS,
    }
    if _gradio_major() >= 6:
        launch_kwargs["theme"] = _theme
    if hasattr(gr, "I18n"):
        launch_kwargs["i18n"] = gr.I18n(
            en={
                "image.no_webcam_support": (
                    "Webcam blocked by browser: on laptop open http://127.0.0.1:"
                    f"{args.port} (not 0.0.0.0); on mobile open the https://*.gradio.live "
                    "link directly in Chrome/Safari (not WhatsApp/Telegram in-app browser) "
                    "or run `python app.py --https`."
                )
            }
        )

    if use_https:
        if args.ssl_cert and args.ssl_key:
            cert_path, key_path = args.ssl_cert, args.ssl_key
        else:
            cert_path, key_path = _ensure_self_signed_cert(Path(".gradio"), lan_ip)
        launch_kwargs["ssl_certfile"] = cert_path
        launch_kwargs["ssl_keyfile"] = key_path
        launch_kwargs["ssl_verify"] = False
        print(f"[app] HTTPS enabled for laptop & mobile LAN webcam:")
        print(f"      Laptop : https://localhost:{args.port}")
        print(f"      Mobile : https://{lan_ip}:{args.port}  (accept self-signed cert prompt once)")
    else:
        print(f"[app] Laptop webcam URL : http://127.0.0.1:{args.port}  (avoid 0.0.0.0 / plain LAN IP)")
        if not args.no_share:
            print(f"[app] Mobile webcam tip : open the https://*.gradio.live share link in Chrome/Safari (not an in-app browser).")
            print(f"                          If the Gradio share tunnel is blocked on Windows, run: python app.py --https")

    demo.launch(**launch_kwargs)
