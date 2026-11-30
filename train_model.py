"""Train the local tomato leaf classifier from the Kaggle image folders."""

import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from models.crop_disease import CLASS_NAMES, IMAGE_SIZE, MODEL_PATH, CropDiseaseCNN


PROJECT_DIR = Path(__file__).resolve().parent
DATASET_ROOT = PROJECT_DIR / "dataset" / "Tomato_Late_blight"
BATCH_SIZE = 64
EPOCHS = 20
SEED = 42
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


class LeafDataset(Dataset):
    def __init__(self, samples, training=False):
        self.samples = samples
        self.training = training

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        if self.training:
            if random.random() < 0.5:
                image = ImageOps.mirror(image)
            if random.random() < 0.25:
                image = ImageOps.flip(image)
            if random.random() < 0.7:
                image = image.rotate(random.uniform(-12, 12))
            if random.random() < 0.7:
                image = ImageEnhance.Color(image).enhance(random.uniform(0.85, 1.15))
                image = ImageEnhance.Brightness(image).enhance(random.uniform(0.85, 1.15))
        image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1)
        return tensor, label


def collect_samples():
    if not DATASET_ROOT.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {DATASET_ROOT}")

    samples_by_class = {name: [] for name in CLASS_NAMES}
    # Late Blight images are directly in the root; other classes are nested.
    for path in DATASET_ROOT.iterdir():
        if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS:
            samples_by_class["Tomato_Late_blight"].append(path)
        elif path.is_dir() and path.name in samples_by_class:
            samples_by_class[path.name].extend(
                file for file in path.rglob("*")
                if file.is_file() and file.suffix.lower() in VALID_EXTENSIONS
            )

    train_samples = []
    validation_samples = []
    rng = random.Random(SEED)
    for label, class_name in enumerate(CLASS_NAMES):
        paths = samples_by_class[class_name]
        if len(paths) < 2:
            raise ValueError(f"Need at least 2 images for {class_name}; found {len(paths)}.")
        rng.shuffle(paths)
        validation_count = max(1, round(len(paths) * 0.2))
        validation_samples.extend((path, label) for path in paths[:validation_count])
        train_samples.extend((path, label) for path in paths[validation_count:])
        print(f"{class_name}: {len(paths)} images")

    rng.shuffle(train_samples)
    rng.shuffle(validation_samples)
    return train_samples, validation_samples


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    train_samples, validation_samples = collect_samples()
    train_loader = DataLoader(
        LeafDataset(train_samples, training=True), batch_size=BATCH_SIZE,
        shuffle=True, num_workers=0
    )
    validation_loader = DataLoader(
        LeafDataset(validation_samples), batch_size=BATCH_SIZE,
        shuffle=False, num_workers=0
    )

    counts = torch.tensor(
        [sum(label == i for _, label in train_samples) for i in range(len(CLASS_NAMES))],
        dtype=torch.float32,
    )
    class_weights = counts.sum() / (len(CLASS_NAMES) * counts)
    model = CropDiseaseCNN()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=1
    )

    best_accuracy = -1.0
    stale_epochs = 0
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Training on {len(train_samples)} images; validating on {len(validation_samples)}.")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        for images, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * labels.size(0)

        model.eval()
        correct = 0
        total = 0
        with torch.inference_mode():
            for images, labels in validation_loader:
                predictions = model(images).argmax(dim=1)
                correct += int((predictions == labels).sum().item())
                total += labels.size(0)
        accuracy = correct / max(total, 1)
        scheduler.step(accuracy)
        mean_loss = train_loss / len(train_samples)
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"train loss {mean_loss:.4f} | validation accuracy {accuracy:.1%}"
        )

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            stale_epochs = 0
            temporary_path = MODEL_PATH.with_suffix(".tmp")
            torch.save({"state_dict": model.state_dict()}, temporary_path)
            temporary_path.replace(MODEL_PATH)
        else:
            stale_epochs += 1
            if stale_epochs >= 2:
                print("Stopping early because validation accuracy stopped improving.")
                break

    print(f"Saved best local model to: {MODEL_PATH}")
    print(f"Best validation accuracy: {best_accuracy:.1%}")


if __name__ == "__main__":
    main()

