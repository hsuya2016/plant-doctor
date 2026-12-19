"""CNN plant/disease classifier (EfficientNet-B0 trained on the New Plant Diseases dataset)."""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
MODEL_PATH = MODEL_DIR / "plant_model.pt"
CLASSES_PATH = MODEL_DIR / "class_names.json"

# Class order of the Kaggle dataset (ImageFolder = alphabetical). Overridden by model/class_names.json.
DEFAULT_CLASSES = [
    "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy",
    "Blueberry___healthy", "Cherry_(including_sour)___Powdery_mildew", "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight", "Corn_(maize)___healthy", "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)", "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)", "Peach___Bacterial_spot", "Peach___healthy",
    "Pepper,_bell___Bacterial_spot", "Pepper,_bell___healthy", "Potato___Early_blight", "Potato___Late_blight",
    "Potato___healthy", "Raspberry___healthy", "Soybean___healthy", "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch", "Strawberry___healthy", "Tomato___Bacterial_spot", "Tomato___Early_blight",
    "Tomato___Late_blight", "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite", "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus", "Tomato___healthy",
]


def pretty_label(raw: str) -> tuple[str, str]:
    """'Tomato___Late_blight' -> ('Tomato', 'Late blight')."""
    plant, _, cond = raw.partition("___")
    plant = plant.replace("_", " ").replace(",", "").replace("  ", " ").strip()
    cond = cond.replace("_", " ").strip()
    if cond.lower() == "healthy":
        cond = "Healthy"
    return plant, cond


class PlantClassifier:
    def __init__(self, model_path: Path = MODEL_PATH, classes_path: Path = CLASSES_PATH):
        import torch
        from torchvision import models, transforms

        self.torch = torch
        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
        state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        self.classes = json.loads(classes_path.read_text()) if classes_path.exists() else DEFAULT_CLASSES
        n = ckpt.get("num_classes", len(self.classes)) if isinstance(ckpt, dict) else len(self.classes)
        self.val_acc = ckpt.get("val_acc") if isinstance(ckpt, dict) else None
        img_size = ckpt.get("img_size", 224) if isinstance(ckpt, dict) else 224

        self.model = models.efficientnet_b0(weights=None)
        self.model.classifier[1] = torch.nn.Linear(self.model.classifier[1].in_features, n)
        self.model.load_state_dict(state)
        self.model.eval()
        self.tf = transforms.Compose([
            transforms.Resize(int(img_size * 256 / 224)), transforms.CenterCrop(img_size), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def predict(self, img: Image.Image, top_k: int = 3) -> list[dict]:
        x = self.tf(img.convert("RGB")).unsqueeze(0)
        with self.torch.no_grad():
            probs = self.torch.softmax(self.model(x), dim=1)[0]
        conf, idx = probs.topk(top_k)
        out = []
        for c, i in zip(conf.tolist(), idx.tolist()):
            plant, cond = pretty_label(self.classes[i])
            out.append({"label": self.classes[i], "plant": plant, "condition": cond, "confidence": c})
        return out


def model_available() -> bool:
    return MODEL_PATH.exists()
