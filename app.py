"""Date variety classifier: a small web app that uses only the ONNX model (no PyTorch).

Run:  python app.py   then open the link it prints.
Needs date_classifier.onnx and labels.json, both created by the notebook.
"""
import json
from pathlib import Path

import gradio as gr
import numpy as np
import onnxruntime as ort
from PIL import Image

HERE = Path(__file__).parent
CONFIG = json.loads((HERE / "labels.json").read_text(encoding="utf-8"))
SESSION = ort.InferenceSession(str(HERE / "date_classifier.onnx"), providers=["CPUExecutionProvider"])


def prepare(image):
    """Same steps as eval_transform in the notebook: resize, center crop, normalize."""
    size = CONFIG["img_size"]
    image = image.convert("RGB").resize((256, 256), Image.BILINEAR)
    edge = (256 - size) // 2
    image = image.crop((edge, edge, edge + size, edge + size))
    x = np.asarray(image, dtype=np.float32) / 255
    x = (x - np.array(CONFIG["mean"], dtype=np.float32)) / np.array(CONFIG["std"], dtype=np.float32)
    return x.transpose(2, 0, 1)[None]


def classify(image):
    if image is None:
        return {}
    scores = SESSION.run(None, {"image": prepare(image)})[0][0]
    probs = np.exp(scores - scores.max())
    probs /= probs.sum()
    return {name: float(p) for name, p in zip(CONFIG["class_names"], probs)}


demo = gr.Interface(
    fn=classify,
    inputs=gr.Image(type="pil", label="Photo of a date"),
    outputs=gr.Label(num_top_classes=3, label="Variety"),
    title="Saudi Date Variety Classifier",
    description="Upload a photo of one date. The model knows 9 varieties and always picks one of them, "
                "so check the confidence.",
)

if __name__ == "__main__":
    demo.launch()
