import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core import feather_mask, pass_sizes, frequency_lock, gaussian_blur, low_frequency_difference, parse_reply, tile_grid  # noqa: E402


def test_grid_covers_canvas_with_full_size_tiles():
    for w, h in [(2048, 1366), (1024, 1024), (700, 3000), (4096, 4096)]:
        boxes = tile_grid(w, h, 1024, 128)
        cover = torch.zeros(h, w)
        for x0, y0, x1, y1 in boxes:
            assert x1 - x0 == min(1024, w) and y1 - y0 == min(1024, h)
            cover[y0:y1, x0:x1] += 1
        assert cover.min() >= 1


def test_feather_merge_of_identical_tiles_is_identity():
    w, h = 2048, 1366
    image = torch.rand(1, h, w, 3)
    acc = torch.zeros_like(image)
    weight = torch.zeros(1, h, w, 1)
    for box in tile_grid(w, h, 1024, 128):
        x0, y0, x1, y1 = box
        m = feather_mask(box, w, h, 128).clamp_min(1e-4)[None, :, :, None]
        acc[:, y0:y1, x0:x1] += image[:, y0:y1, x0:x1] * m
        weight[:, y0:y1, x0:x1] += m
    assert torch.allclose(acc / weight, image, atol=1e-5)


def test_frequency_lock_keeps_base_colour_and_new_detail():
    base = torch.full((1, 256, 256, 3), 0.5)
    detail = (torch.rand(1, 256, 256, 3) - 0.5) * 0.2
    generated = (base + 0.15 + detail).clamp(0, 1)  # colour shifted plus new detail
    locked = frequency_lock(generated, base, 4.0, 1.0)
    assert abs(locked.mean().item() - 0.5) < 0.01
    hf = locked - gaussian_blur(locked, 4.0)
    assert hf.abs().mean() > 0.02
    assert low_frequency_difference(locked, base[:, :64, :64]) < 0.01


def test_parse_reply():
    assert parse_reply('Sure!\n```json\n{"prompt": "granite {grain}", "people": false}\n```') == {"prompt": "granite {grain}", "people": False}
    assert parse_reply("{bad} then {\"same\": true}") == {"same": True}
    assert parse_reply("no json") == {}


def test_pass_sizes_end_on_exact_scale_with_steps_up_to_2x():
    assert pass_sizes(1024, 768, 4) == [(2048, 1536), (4096, 3072)]
    assert pass_sizes(512, 512, 2) == [(1024, 1024)]
    assert pass_sizes(512, 512, 1) == [(512, 512)]
    assert pass_sizes(500, 300, 3)[-1] == (1500, 900)
    for scale in (1.5, 2, 3, 5, 8, 10, 16):
        sizes = [(512, 512)] + pass_sizes(512, 512, scale)
        assert sizes[-1][0] == round(512 * scale)
        assert all(b[0] / a[0] <= 2.0 + 1e-6 for a, b in zip(sizes, sizes[1:]))


def test_structure_guard_removes_invented_shapes_and_keeps_agreeing_detail():
    from core import structure_guard
    reference = torch.full((1, 128, 128, 3), 0.5)
    canvas = reference.clone()
    generated = reference + (torch.rand(1, 128, 128, 3) - 0.5) * 0.1  # fine detail only
    generated[:, 40:80, 40:80] = 0.95  # an invented bright object
    locked = frequency_lock(generated, reference, 3.0, 1.0)
    out = structure_guard(locked, generated, reference, canvas, 3.0, 1.0)
    assert (out[:, 55:65, 55:65] - canvas[:, 55:65, 55:65]).abs().max() < 0.02
    assert torch.allclose(out[:, :20, :20], locked[:, :20, :20])
