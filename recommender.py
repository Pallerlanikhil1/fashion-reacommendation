from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet50_Weights, resnet50


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
DEMO_ITEMS = (
    ("Indigo Denim Jacket", "Jackets"),
    ("Light-wash Denim Jacket", "Jackets"),
    ("Sand Utility Jacket", "Jackets"),
    ("Cream Canvas Sneaker", "Sneakers"),
    ("Ivory Tennis Sneaker", "Sneakers"),
    ("Forest Running Sneaker", "Sneakers"),
    ("Black Leather Tote", "Bags"),
    ("Brown Leather Tote", "Bags"),
    ("Burgundy Saddle Bag", "Bags"),
)


def load_image(source):
    try:
        with Image.open(source) as image:
            if image.width * image.height > 25_000_000:
                raise ValueError("Maximum image size is 25 megapixels.")
            return ImageOps.exif_transpose(image).convert("RGB")
    except Image.DecompressionBombError as error:
        raise ValueError("Image dimensions are too large.") from error


@dataclass(frozen=True)
class Item:
    key: str
    name: str
    category: str
    path: Path
    crop: tuple[int, int, int, int] | None = None

    def image(self):
        image = load_image(self.path)
        return image.crop(self.crop) if self.crop else image


def demo_catalog(path):
    with Image.open(path) as sheet:
        width, height = sheet.size
    items = []
    for index, (name, category) in enumerate(DEMO_ITEMS):
        row, column = divmod(index, 3)
        box = (column * width // 3, row * height // 3,
               (column + 1) * width // 3, (row + 1) * height // 3)
        items.append(Item(f"demo-{index}", name, category, path, box))
    return items


def scan_catalog(root):
    items = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        relative = path.relative_to(root)
        category = relative.parts[0] if len(relative.parts) > 1 else "Uncategorized"
        name = path.stem.replace("_", " ").replace("-", " ").title()
        items.append(Item(relative.as_posix(), name, category, path))
    return items


class ResNetEncoder:
    def __init__(self, weights=ResNet50_Weights.IMAGENET1K_V2):
        self.transform = ResNet50_Weights.IMAGENET1K_V2.transforms()
        self.model = resnet50(weights=weights)
        self.model.fc = nn.Identity()
        self.model.eval()

    @torch.inference_mode()
    def encode(self, images):
        pixels = torch.stack([self.transform(image) for image in images])
        return F.normalize(self.model(pixels), dim=1)


def build_index(items, encoder, batch_size=16):
    indexed, batches = [], []
    skipped = 0
    for start in range(0, len(items), batch_size):
        images = []
        for item in items[start:start + batch_size]:
            try:
                image = item.image()
            except (OSError, ValueError):
                skipped += 1
                continue
            images.append(image)
            indexed.append(item)
        if images:
            batches.append(encoder.encode(images))
    if not batches:
        raise ValueError("The catalog contains no readable images.")
    return indexed, torch.cat(batches), skipped


def recommend(items, embeddings, query, *, limit, category=None, exclude=None):
    scores = (embeddings @ query).clamp(-1, 1).tolist()
    matches = [
        (item, score)
        for item, score in zip(items, scores, strict=True)
        if item.key != exclude and (category is None or item.category == category)
    ]
    return sorted(matches, key=lambda match: (-match[1], match[0].key))[:limit]
