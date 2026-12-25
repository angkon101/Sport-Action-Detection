"""Gradio web app (works on Colab/Kaggle with --share):  python apps/app_gradio.py [--share]"""

import argparse
import tempfile

import gradio as gr

from _common import load_recognizer

rec = None


def analyse(video):
    global rec
    if video is None:
        return {}, None, ""
    rec = rec or load_recognizer()
    r = rec.predict_video(video)
    out = rec.save_annotated(r, tempfile.mktemp(suffix=".mp4"))
    info = (f"Gates: {', '.join(f'{k} {v:.2f}' for k, v in (r['gates'] or {}).items())}\n"
            f"Person in {r['person_frames']}/16 frames, object in {r['object_frames']}/16; {r['seconds_total']:.1f}s")
    return {c: p for c, p in r["top"]}, str(out), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()
    demo = gr.Interface(
        analyse, gr.Video(label="Sports clip (upload or record)", sources=["upload", "webcam"]),
        [gr.Label(num_top_classes=5, label="Top-5"), gr.Video(label="Annotated sampled frames"), gr.Textbox(label="Details")],
        title="CMAT-HOI sports action recognition", flagging_mode="never")
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
