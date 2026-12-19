"""Native-resolution perturbations. The two studies use different filters and noise seeds."""

import io
import zlib
from collections.abc import Callable

import cv2
import numpy as np
from PIL import Image, ImageFilter

from .experiments import generator

PostProcess = Callable[[Image.Image, str], Image.Image]


def jpeg(image: Image.Image, quality: int) -> Image.Image:
    """Encode and decode the image at the requested JPEG quality."""
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return Image.open(buffer).convert("RGB")


def resize(
    image: Image.Image, factor: float, *, upsample: Image.Resampling = Image.Resampling.BILINEAR
) -> Image.Image:
    """Downscale by `factor` and back up to the original size, losing detail."""
    small = (round(image.width * factor), round(image.height * factor))
    return image.resize(small, Image.Resampling.BICUBIC).resize(image.size, upsample)


def gaussian_blur(image: Image.Image, sigma: float) -> Image.Image:
    """Blur the image with a Gaussian filter."""
    return image.filter(ImageFilter.GaussianBlur(sigma))


def pixel_noise(image: Image.Image, std: float) -> Image.Image:
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    rng = generator(zlib.crc32(image.tobytes()))
    noisy = pixels + rng.normal(0.0, std, pixels.shape)
    return Image.fromarray((np.clip(noisy, 0.0, 1.0) * 255.0).round().astype(np.uint8))


def jpeg_quality(quality: int) -> PostProcess:
    return lambda image, _name: jpeg(image, quality)


def rescale(factor: float) -> PostProcess:
    return lambda image, _name: resize(image, factor, upsample=Image.Resampling.BICUBIC)


def blur(sigma: float) -> PostProcess:
    def apply(image: Image.Image, _name: str) -> Image.Image:
        return Image.fromarray(cv2.GaussianBlur(np.asarray(image), (0, 0), sigma))

    return apply


def paired_noise(sigma: float) -> PostProcess:
    def apply(image: Image.Image, name: str) -> Image.Image:
        rng = generator(zlib.crc32(name.encode()))
        noisy = np.asarray(image, dtype=np.float64) + rng.normal(
            0.0, sigma, size=np.asarray(image).shape
        )
        return Image.fromarray(np.clip(np.rint(noisy), 0, 255).astype(np.uint8))

    return apply


def residual_features(image: np.ndarray, sigma: float, windows: tuple[int, ...]) -> np.ndarray:
    """Log residual energy relative to the whole image, one row per pixel."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    energy = (gray - cv2.GaussianBlur(gray, (0, 0), sigma)) ** 2
    image_level = np.log(energy.mean() + 1e-8)
    local_levels = [np.log(cv2.blur(energy, (window, window)) + 1e-8) for window in windows]
    return np.stack(local_levels, axis=-1).reshape(-1, len(windows)) - image_level


def resize_mask(mask: np.ndarray, size: int) -> np.ndarray:
    return cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)


def resize_probability(probability: np.ndarray, size: int) -> np.ndarray:
    return cv2.resize(probability, (size, size), interpolation=cv2.INTER_LINEAR)
