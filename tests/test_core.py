import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core import pass_sizes, seam_masks, frequency_lock, gaussian_blur, low_frequency_difference, parse_reply, tile_grid  # noqa: E402


def test_grid_covers_canvas_with_full_size_tiles():
    for w, h in [(2048, 1366), (1024, 1024), (700, 3000), (4096, 4096)]:
        boxes = tile_grid(w, h, 1024, 128)
        cover = torch.zeros(h, w)
        for x0, y0, x1, y1 in boxes:
            assert x1 - x0 == min(1024, w) and y1 - y0 == min(1024, h)
            cover[y0:y1, x0:x1] += 1
        assert cover.min() >= 1


def test_seam_masks_keep_a_band_of_finished_neighbours_and_ramp_over_it():
    w, h = 1920, 1024
    first, second = tile_grid(w, h, 1024, 128)
    done = torch.zeros(h, w, dtype=torch.bool)
    keep, weight = seam_masks(done[:, first[0]:first[2]], first, w, h, 64)
    assert not keep.any() and (weight == 1).all()
    done[:, first[0]:first[2]] = True
    keep, weight = seam_masks(done[:, second[0]:second[2]], second, w, h, 64)
    assert keep[:, :64].all() and not keep[:, 64:].any()  # image borders are not seams
    assert weight[0, 0] == 0 and (weight[:, 64:] == 1).all()
    assert (weight[0, 1:64] > weight[0, :63]).all()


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


def test_pass_sizes_end_on_exact_scale_first_pass_up_to_4x_then_2x():
    assert pass_sizes(1024, 768, 4) == [(4096, 3072)]
    assert pass_sizes(512, 512, 16) == [(2048, 2048), (4096, 4096), (8192, 8192)]
    assert pass_sizes(512, 512, 1) == [(512, 512)]
    assert pass_sizes(500, 300, 3) == [(1500, 900)]
    for scale in (1.5, 2, 3, 5, 8, 10, 16, 64):
        sizes = [(512, 512)] + pass_sizes(512, 512, scale)
        assert sizes[-1][0] == round(512 * scale) and sizes[1][0] <= 2048
        assert all(b[0] / a[0] <= 2.0 + 1e-6 for a, b in zip(sizes[1:], sizes[2:]))
