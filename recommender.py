from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet50_Weights, resnet50


def load_image(source):
    try:
        with Image.open(source, formats=["JPEG", "PNG", "WEBP"]) as image:
            if image.width * image.height > 25_000_000:
                raise ValueError("Maximum image size is 25 megapixels.")
            return ImageOps.exif_transpose(image).convert("RGB")
    except Image.DecompressionBombError as error:
        raise ValueError("Image dimensions are too large.") from error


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
