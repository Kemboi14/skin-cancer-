"""Gradio web demo. RESEARCH / EDUCATION ONLY - NOT A MEDICAL DEVICE."""

from __future__ import annotations

import argparse
from pathlib import Path

from skinlesion.constants import CLASS_NAMES, DISCLAIMER
from skinlesion.predict import Predictor

DISCLAIMER_HTML = f"""
<div style="border:3px solid #b91c1c;background:#fef2f2;color:#7f1d1d;padding:14px 18px;
border-radius:8px;font-size:1.05em;line-height:1.45">
<strong style="font-size:1.15em">&#9888; Medical disclaimer</strong><br>{DISCLAIMER}
<br><br>A low "melanoma" probability does <strong>not</strong> mean a lesion is safe.
Uploaded images are processed in memory only and are not stored by this app.
</div>
"""


def build_demo(checkpoint: str | Path):
    import gradio as gr

    predictor = Predictor(checkpoint)

    def classify(image):
        if image is None:
            return {}
        probs = predictor.predict(image)
        return {f"{c} - {CLASS_NAMES[c]}": p for c, p in probs.items()}

    with gr.Blocks(title="Skin lesion classifier (research demo)") as demo:
        gr.HTML(DISCLAIMER_HTML)
        gr.Markdown(
            "## Dermoscopic lesion classifier - research demo\n"
            f"Model: `{predictor.spec.arch}` trained on HAM10000 (7 classes). "
            "Expects a **dermoscopic** image; ordinary phone photos are out of "
            "distribution and results on them are meaningless. HAM10000 is "
            "dominated by lighter skin tones, so performance on darker skin is unknown."
        )
        with gr.Row():
            inp = gr.Image(type="pil", label="Dermoscopic image")
            out = gr.Label(num_top_classes=7, label="Model class probabilities (not a diagnosis)")
        gr.Button("Classify", variant="primary").click(classify, inp, out)
        gr.HTML(DISCLAIMER_HTML)
    return demo


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="create a public Gradio link")
    args = p.parse_args(argv)
    build_demo(args.checkpoint).launch(
        server_name=args.host, server_port=args.port, share=args.share
    )


if __name__ == "__main__":
    main()
