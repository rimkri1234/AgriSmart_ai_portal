"""Local tomato disease classifier trained from this project's Kaggle dataset."""

import logging
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn


MODEL_PATH = Path(__file__).with_name("crop_disease_model.pth")
IMAGE_SIZE = 96
CLASS_NAMES = [
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_Septoria_leaf_spot",
    "Tomato_healthy",
]
DISPLAY_NAMES = {
    "Tomato_Early_blight": "Early Blight",
    "Tomato_Late_blight": "Late Blight",
    "Tomato_Septoria_leaf_spot": "Septoria Leaf Spot",
    "Tomato_healthy": "Healthy",
}
CROP_GUIDANCE = {
    "Tomato": [
        ("Early blight", "Older leaves may show brown spots with ring-like patterns."),
        ("Late blight", "Look for rapidly spreading dark, water-soaked patches, especially in cool, wet weather."),
        ("Septoria leaf spot", "Small dark leaf spots can develop pale centers and yellowing around them."),
    ],
    "Wheat": [
        ("Rust", "Orange, yellow, or dark powdery pustules may appear on leaves or stems."),
        ("Powdery mildew", "White powder-like patches can develop on leaves and stems."),
        ("Loose smut", "Heads may appear as dark, dusty masses instead of healthy grain."),
    ],
    "Potato": [
        ("Early blight", "Older leaves may develop brown target-like spots with yellowing."),
        ("Late blight", "Dark, water-soaked leaf patches can spread quickly in cool, humid conditions."),
        ("Bacterial wilt", "Sudden wilting may occur while leaves remain green; confirm with a local expert."),
    ],
    "Maize": [
        ("Northern leaf blight", "Long, grey-green or tan cigar-shaped lesions may form on leaves."),
        ("Common rust", "Small raised reddish-brown pustules may appear on both leaf surfaces."),
        ("Fall armyworm", "Leaves may show ragged feeding and sawdust-like frass in the whorl."),
    ],
    "Rice": [
        ("Rice blast", "Diamond-shaped leaf lesions may have grey centers and darker margins."),
        ("Bacterial leaf blight", "Yellowing and drying can begin at leaf tips or edges."),
        ("Sheath blight", "Oval green-grey lesions may appear near the waterline on leaf sheaths."),
    ],
}
logger = logging.getLogger(__name__)


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.layers(x)


class CropDiseaseCNN(nn.Module):
    def __init__(self, class_count=len(CLASS_NAMES)):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 16),
            ConvBlock(16, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 96),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.35),
            nn.Linear(96, class_count),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


@lru_cache(maxsize=1)
def get_disease_model():
    if not MODEL_PATH.is_file() or MODEL_PATH.stat().st_size == 0:
        raise FileNotFoundError(
            "Local model weights are missing. Run python train_model.py from the project folder."
        )
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model = CropDiseaseCNN()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def _image_tensor(image):
    image = ImageOps.exif_transpose(image).convert("RGB").resize(
        (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR
    )
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)


def _prediction_probabilities(model, image):
    variants = [image]
    variants.append(ImageOps.mirror(image))
    variants.append(image.rotate(6, resample=Image.Resampling.BILINEAR))
    variants.append(image.rotate(-6, resample=Image.Resampling.BILINEAR))

    probabilities = []
    with torch.inference_mode():
        for variant in variants:
            tensor = _image_tensor(variant)
            probabilities.append(torch.softmax(model(tensor), dim=1)[0])
    return torch.stack(probabilities).mean(dim=0)


def _describe_disease(class_name):
    descriptions = {
        "Tomato_Early_blight": "The model detected a pattern similar to tomato early blight. Check older leaves and nearby plants; confirm with a local agriculture professional before treatment.",
        "Tomato_Late_blight": "The model detected a pattern similar to tomato late blight. This can spread quickly in suitable conditions; inspect nearby plants and seek prompt local agriculture advice.",
        "Tomato_Septoria_leaf_spot": "The model detected a pattern similar to Septoria leaf spot. Check whether spots are spreading on lower leaves and confirm locally before choosing treatment.",
        "Tomato_healthy": "The model detected no listed disease pattern in this image. Keep monitoring the plant, since early symptoms may be difficult to see.",
    }
    return descriptions[class_name]


def predict_crop_disease(image_path, selected_crop):
    if (selected_crop or "").strip().lower() != "tomato":
        return {"error": "This locally trained model supports Tomato only. Select Tomato and try again."}

    try:
        with Image.open(image_path) as image:
            probabilities = _prediction_probabilities(get_disease_model(), image)
    except ImportError:
        return {"error": "PyTorch or NumPy is missing. Install dependencies from requirements.txt and restart the app."}
    except Exception as exc:
        logger.exception("Local tomato disease model inference failed")
        return {"error": f"Could not run the local tomato model ({type(exc).__name__}: {exc}). Check the terminal for details."}

    index = int(torch.argmax(probabilities).item())
    confidence = float(probabilities[index].item())
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        return {"error": "The model returned an invalid confidence score. Please try another image."}
    if confidence < 0.65:
        return {"error": "The model is unsure about this image. Upload a clear, close-up, well-lit tomato leaf photo."}

    class_name = CLASS_NAMES[index]
    return {
        "crop": "Tomato",
        "disease": DISPLAY_NAMES[class_name],
        "description": _describe_disease(class_name),
        "confidence": round(confidence * 100, 1),
        "error": None,
    }

