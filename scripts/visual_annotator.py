"""Image-relative Grad-CAM markers for the research viewer."""

from dataclasses import dataclass
import math

import cv2
from matplotlib import colormaps
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from src.preprocessing import Box

ORIGINAL = "Original photo"
POINTER = "Arrow + focus ring"
HEAT_POINTER = "Heatmap + arrow"
HEATMAP = "Heatmap only"
FOCUS_LABEL = "Model focus region (influenced this score)"


@dataclass(frozen=True)
class FocusRegion:
    normalized_xy: tuple[float, float] | None
    radius: float
    zone: str | None
    mean_attribution: float | None
    border_warning: bool
    field_found: bool


@dataclass(frozen=True)
class AttributionView:
    photo: Image.Image
    heat: np.ndarray
    focus: FocusRegion


def zoom_box(size: tuple[int, int], zoom: float) -> Box:
    width, height = size
    return (
        round(width * (1 - 1 / zoom) / 2), round(height * (1 - 1 / zoom) / 2),
        round(width * (1 + 1 / zoom) / 2), round(height * (1 + 1 / zoom) / 2),
    )


def _inner_field(photo: Image.Image) -> np.ndarray:
    pixels = np.asarray(photo).max(axis=2)
    level = float(np.clip(np.percentile(pixels, 95) * 0.10, 8, 20))
    mask = (pixels > level).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    field = np.zeros_like(mask)
    if not contours:
        return field.astype(bool)
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    if area < field.size * 0.12:
        return field.astype(bool)
    cv2.drawContours(field, [contour], 0, 1, thickness=cv2.FILLED)
    margin = max(1, round(0.05 * math.sqrt(area / math.pi)))
    distance = cv2.distanceTransform(np.pad(field, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    return distance > margin


def _focus(heat: np.ndarray, field: np.ndarray, threshold: float) -> FocusRegion:
    total = float(heat.sum(dtype=np.float64))
    field_found = bool(field.any())
    border = bool(field_found and total > 0 and heat[~field].sum(dtype=np.float64) / total > 0.35)
    diffuse = FocusRegion(None, 0, None, None, border, field_found)
    if not field_found:
        return diffuse
    values = heat[field]
    peak = float(values.max())
    if peak <= 0 or float(np.percentile(values, 50)) >= peak * 0.6:
        return diffuse
    normalized = heat / peak
    seed_level = max(0.50, float(np.percentile(values, 85)) / peak)
    seeds = field & (normalized >= seed_level)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(seeds.astype(np.uint8))
    candidates = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= max(4, len(values) * 0.001)]
    if not candidates:
        return diffuse
    masses = np.bincount(labels.ravel(), weights=normalized.ravel(), minlength=count)
    primary = max(candidates, key=lambda i: masses[i])
    cluster = labels == primary
    if cluster.sum() > len(values) * 0.30:
        return diffuse
    y, x = np.unravel_index(np.where(cluster, heat, -1).argmax(), heat.shape)
    outline = field & (normalized >= normalized[y, x] * threshold)
    _, outline_labels = cv2.connectedComponents(outline.astype(np.uint8))
    area = int((outline_labels == outline_labels[y, x]).sum())
    height, width = heat.shape
    radius = float(np.clip(math.sqrt(area / math.pi) / min(width, height), 0.03, 0.14))
    nx, ny = float(x / width), float(y / height)
    vertical = "upper" if ny < 1 / 3 else "lower" if ny > 2 / 3 else ""
    horizontal = "left" if nx < 1 / 3 else "right" if nx > 2 / 3 else ""
    position = " ".join(part for part in (vertical, horizontal) if part)
    zone = f"{position} of the photo" if position else "central image area"
    return FocusRegion((nx, ny), radius, zone, float(heat[cluster].mean()), border, True)


def prepare_attribution(
    photo: Image.Image, heat: np.ndarray, source_box: Box, threshold: float = 0.70,
) -> AttributionView:
    """Project the model's content map into the oriented source photo before zoom."""
    if heat.ndim != 2 or not heat.size or not np.isfinite(heat).all():
        raise ValueError("Expected a finite two-dimensional attribution map.")
    view = ImageOps.exif_transpose(photo).convert("RGB")
    width, height = view.size
    view.thumbnail((800, 800), Image.Resampling.BILINEAR)
    x0, y0, x1, y1 = source_box
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError("Attribution crop is outside the oriented photo.")
    left, top = x0 * view.width // width, y0 * view.height // height
    right = min(view.width, max(left + 1, round(x1 * view.width / width)))
    bottom = min(view.height, max(top + 1, round(y1 * view.height / height)))
    aligned = np.zeros((view.height, view.width), dtype=np.float32)
    aligned[top:bottom, left:right] = cv2.resize(
        np.maximum(heat, 0).astype(np.float32), (right - left, bottom - top), interpolation=cv2.INTER_LINEAR,
    )
    field = _inner_field(view)
    focus = _focus(aligned, field, threshold)
    return AttributionView(view, np.where(field, aligned, 0), focus)


def _draw_marker(
    image: Image.Image, center: tuple[float, float], radius: float, color: str, arrow: bool, ring: bool,
) -> None:
    draw = ImageDraw.Draw(image)
    x, y = center
    stroke = max(2, round(image.width * 0.008))
    if ring:
        bounds = (x - radius, y - radius, x + radius, y + radius)
        draw.ellipse(bounds, outline="#0B1220", width=stroke + 2)
        draw.ellipse(bounds, outline=color, width=stroke)
    if arrow:
        font = ImageFont.load_default(size=max(12, round(image.width * 0.045)))
        padding = stroke + 4
        label = "Model focus"
        text_width = math.ceil(font.getlength(label))
        pill_width, pill_height = text_width + 2 * padding, sum(font.getmetrics()) + 2 * padding
        if min(image.width - pill_width, image.height - pill_height) < 2 * padding:
            return
        left = padding if x > image.width / 2 else image.width - pill_width - padding
        top = padding if y > image.height / 2 else image.height - pill_height - padding
        start = (left + pill_width / 2, top + pill_height / 2)
        dx, dy = x - start[0], y - start[1]
        distance = math.hypot(dx, dy)
        if distance > radius + padding:
            ux, uy = dx / distance, dy / distance
            tip = (x - ux * radius, y - uy * radius)
            head = max(7, 3 * stroke)
            tail = (tip[0] - ux * head, tip[1] - uy * head)
            triangle = (tip, (tail[0] - uy * head / 2, tail[1] + ux * head / 2),
                        (tail[0] + uy * head / 2, tail[1] - ux * head / 2))
            draw.line((start, tip), fill="#0B1220", width=stroke + 3)
            draw.line((start, tip), fill=color, width=stroke)
            draw.polygon(triangle, fill=color, outline="#0B1220", width=1)
            draw.rounded_rectangle((left, top, left + pill_width, top + pill_height),
                                   radius=padding, fill="#0B1220", outline=color, width=1)
            draw.text((left + padding, top + padding), label, font=font, anchor="lt", fill="#FFFFFF")


def render_attribution(
    view: AttributionView, mode: str, *, zoom: float = 1.0, opacity: float = 0.40,
    heat_scale: float | None = None, color: str = "#22D3EE", arrow: bool = True, ring: bool = True,
) -> tuple[Image.Image, bool]:
    """Render the visible crop. Return whether its marker target is in view."""
    x0, y0, x1, y1 = box = zoom_box(view.photo.size, zoom)
    photo = view.photo.crop(box)
    if mode in (HEATMAP, HEAT_POINTER):
        peak = float(view.heat.max()) if heat_scale is None else heat_scale
        if peak > 0:
            values = np.clip(view.heat[y0:y1, x0:x1] / peak, 0, 1)
            colors = Image.fromarray(np.uint8(colormaps["inferno"](values)[..., :3] * 255))
            alpha = Image.fromarray(np.uint8(values * np.clip(opacity, 0, 0.75) * 255))
            photo = Image.composite(colors, photo, alpha)
    if view.focus.normalized_xy is None:
        return photo, False
    nx, ny = view.focus.normalized_xy
    x, y = nx * view.photo.width - x0, ny * view.photo.height - y0
    visible = 0 <= x < photo.width and 0 <= y < photo.height
    if visible and mode in (POINTER, HEAT_POINTER) and (arrow or ring):
        # Redraw after cropping so the leader and callout stay in the visible frame.
        scale = 2
        # Keep the outline inside the crop even if zoom brings the target near an edge.
        radius = min(view.focus.radius * min(view.photo.size), x, y, photo.width - x - 1, photo.height - y - 1)
        if radius >= 2:
            canvas = Image.new("RGBA", (photo.width * scale, photo.height * scale))
            _draw_marker(canvas, (x * scale, y * scale), radius * scale, color, arrow, ring)
            photo = Image.alpha_composite(photo.convert("RGBA"), canvas.resize(photo.size, Image.Resampling.LANCZOS))
            photo = photo.convert("RGB")
        else:
            visible = False
    return photo, visible
