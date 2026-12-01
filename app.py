import argparse
import os
import json
import cv2
import numpy as np
import torch
import gradio as gr
from unified_detector import RealTimeSignDetector
from record_my_signs import STARTER_SIGNS, format_clip_progress, process_video_clip

# Initialize the detector
detector = RealTimeSignDetector()


def predict_live_frame(frame_rgb):
    """Process one live webcam frame from Gradio streaming and return annotated RGB + sentence."""
    if frame_rgb is None:
        return None, ""
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    annotated_bgr = detector.process_frame(frame_bgr)
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    sentence_text = " ".join(detector.sentence) if detector.sentence else "Perform a sign (~1.5s)..."
    return annotated_rgb, sentence_text


def reset_live_detector():
    detector.sequence_buffer.clear()
    detector.prediction_history.clear()
    detector.sentence.clear()
    detector.last_predicted_sign = None
    return "Buffer & sentence cleared."

def predict_video(video_path):
    if not video_path:
        return None, "No video provided", []
    
    cap = cv2.VideoCapture(video_path)
    frames = []
    detector.sequence_buffer.clear()
    detector.sentence.clear()
    
    detected_signs = []
    
    output_path = "output_annotated.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_writer = None
    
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
        
    cap.release()
    if out_writer:
        out_writer.release()
        
    sentence_text = " ".join(detector.sentence) if detector.sentence else "No clear sign sequence recognized."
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

with gr.Blocks(theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate")) as demo:
    gr.Markdown(
        """
        # 🤟 SignLanguageAI — Voice of the Voiceless
        ### Real-Time Indian Sign Language (ISL) to Speech System
        *BiLSTM + Self-Attention Neural Network (Normalized Holistic Features, 60-Frame Rolling Window)*
        """
    )
    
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
                    webcam_options=gr.WebcamOptions(mirror=True),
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
                    webcam_options=gr.WebcamOptions(mirror=True),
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
    args = parser.parse_args()
    demo.launch(server_name="0.0.0.0", share=not args.no_share)
