# Geekatplay Studio - Vladimir Chopine - geekatplay.com
"""Tile grid, seam masks, frequency lock and VLM reply parsing. Pure torch, no ComfyUI imports."""
import json
import math
import re

import torch
import torch.nn.functional as F


def axis_positions(size, tile, overlap):
    """Start offsets of tiles covering `size` px, spread evenly so the last tile ends on the border."""
    if tile >= size:
        return [0]
    n = math.ceil((size - tile) / (tile - overlap)) + 1
    return [round(i * (size - tile) / (n - 1)) for i in range(n)]


def tile_grid(width, height, tile, overlap):
    tw, th = min(tile, width), min(tile, height)
    return [(x, y, x + tw, y + th) for y in axis_positions(height, th, overlap) for x in axis_positions(width, tw, overlap)]


def edge_distance(n, low, high):
    """Distance in px of each of `n` positions to the ends that border a neighbour tile."""
    i = torch.arange(n, dtype=torch.float32)
    d = torch.full((n,), float(n))
    if low:
        d = torch.minimum(d, i)
    if high:
        d = torch.minimum(d, i.flip(0))
    return d


def seam_masks(done, box, width, height, band):
    """Masks for rendering a tile next to finished ones. `done` (h, w bool) marks its pixels a neighbour already rendered.

    keep: finished pixels in the outer `band` px. They stay fixed while the tile is sampled, so the model continues
    its neighbours instead of drawing a second version that has to be cross-faded with theirs.
    weight: paste weight of the new render; it ramps up across the kept band, where both versions are the same picture.
    """
    x0, y0, x1, y1 = box
    dist = torch.minimum(edge_distance(y1 - y0, y0 > 0, y1 < height)[:, None], edge_distance(x1 - x0, x0 > 0, x1 < width)[None, :])
    ramp = 0.5 - 0.5 * torch.cos(math.pi * (dist / band).clamp(0, 1))
    return done & (dist < band), torch.where(done, ramp, torch.ones(()))


def gaussian_blur(image, sigma):
    """Separable Gaussian blur of a BHWC image with reflect padding."""
    if sigma <= 0:
        return image
    radius = max(1, int(sigma * 3))
    k = torch.exp(-(torch.arange(-radius, radius + 1, device=image.device, dtype=image.dtype) ** 2) / (2 * sigma * sigma))
    k = k / k.sum()
    c = image.shape[-1]
    x = image.movedim(-1, 1)
    pad_x = min(radius, x.shape[3] - 1)
    pad_y = min(radius, x.shape[2] - 1)
    x = F.conv2d(F.pad(x, (pad_x, pad_x, 0, 0), mode="reflect"), k[radius - pad_x:radius + pad_x + 1].view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    x = F.conv2d(F.pad(x, (0, 0, pad_y, pad_y), mode="reflect"), k[radius - pad_y:radius + pad_y + 1].view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)
    return x.movedim(1, -1)


def frequency_lock(generated, base, sigma, strength):
    """Keep the generated high frequencies (new detail) on top of the base low frequencies (colour, tone, shapes)."""
    if strength <= 0 or sigma <= 0:
        return generated
    return (generated + strength * (gaussian_blur(base, sigma) - gaussian_blur(generated, sigma))).clamp(0, 1)


def resize(image, width, height):
    return F.interpolate(image.movedim(-1, 1), size=(height, width), mode="bilinear", antialias=True, align_corners=False).movedim(1, -1).clamp(0, 1)


def fit(image, max_side):
    h, w = image.shape[1:3]
    s = max_side / max(h, w)
    if s >= 1:
        return image
    return resize(image, max(1, round(w * s)), max(1, round(h * s)))


def outline_box(thumb, box, scale):
    """Copy of `thumb` with a red rectangle around `box` (canvas pixels times `scale`)."""
    out = thumb.clone()
    h, w = out.shape[1:3]
    x0, y0 = int(box[0] * scale), int(box[1] * scale)
    x1, y1 = min(w, max(x0 + 1, int(box[2] * scale))), min(h, max(y0 + 1, int(box[3] * scale)))
    t = max(2, round(max(h, w) / 150))
    red = torch.tensor([1.0, 0.0, 0.0], dtype=out.dtype)
    out[:, y0:y0 + t, x0:x1, :3] = red
    out[:, max(y0, y1 - t):y1, x0:x1, :3] = red
    out[:, y0:y1, x0:x0 + t, :3] = red
    out[:, y0:y1, max(x0, x1 - t):x1, :3] = red
    return out


def low_frequency_difference(result, reference):
    """Mean absolute difference after shrinking `result` to the size of `reference` (the original region)."""
    h, w = reference.shape[1:3]
    return (resize(result, w, h) - reference).abs().mean().item()


def physical_span(meters):
    if meters >= 1:
        return f"{meters:.1f} m"
    if meters >= 0.01:
        return f"{meters * 100:.1f} cm"
    if meters >= 0.001:
        return f"{meters * 1000:.1f} mm"
    return f"{meters * 1e6:.0f} micrometres"


def parse_reply(text):
    """First JSON object in a VLM reply, or {} when the reply has none."""
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        value = json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
                    if isinstance(value, dict):
                        return value
                    break
        start = text.find("{", start + 1)
    return {}


def as_bool(value):
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "1")
    return bool(value)


def as_text(value):
    return ", ".join(map(str, value)) if isinstance(value, list) else str(value or "").strip()


def original_region(original, box, canvas):
    """The part of `original` under a canvas-pixel `box`, canvas = (width, height)."""
    oh, ow = original.shape[1:3]
    sx, sy = ow / canvas[0], oh / canvas[1]
    x0, y0 = int(box[0] * sx), int(box[1] * sy)
    return original[:, y0:max(y0 + 1, round(box[3] * sy)), x0:max(x0 + 1, round(box[2] * sx)), :3]


def pass_sizes(width, height, scale):
    """Canvas size after each pass, ending exactly at width x height x scale.

    The first pass goes up to 4x, which the original still carries the information for. Later passes
    stay at or below 2x: a restorer asked for more than that from its own output starts to guess.
    """
    first = min(scale, 4.0)
    n = math.ceil(math.log2(scale / first) - 1e-9)
    return [(round(width * first * (scale / first) ** (k / n)), round(height * first * (scale / first) ** (k / n))) for k in range(n)] + [(round(width * scale), round(height * scale))]
