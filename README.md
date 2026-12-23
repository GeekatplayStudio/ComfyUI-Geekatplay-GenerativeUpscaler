# Geekatplay Generative Upscaler

**Geekatplay Studio - Vladimir Chopine** · https://www.geekatplay.com

An upscaler for ComfyUI that makes an image many times larger without changing it.
Set one number, **scale**, and the image comes out that many times larger and sharp, with the same colours, tone, composition, people and objects.
A before/after slider shows where detail was added.

## Quick start

1. Open `example_workflows/GAP-Generative-Upscale.json`.
2. Load your image and set **scale (x times larger)** on the *Generative Upscale* node: 2, 3, 4, 8...
   Final size = original size × scale, exactly.
3. Run, then drag the slider on **Before / After**: the original stretched to the new size on one side, the result on the other.
   The slider is ComfyUI's *Compare Images* node and needs Nodes 2.0.

## How it works

```
original ─► pass 1, up to 4x: resize, then SeedVR2 restores the canvas tile by tile
        ─► further passes, up to 2x each: resize
   every pass, when detail > 0:
        Analyze + Tile Prompts (VLM) ... a detail prompt per tile, written from the tile, its place
                                         in the picture and how much of the real world it covers
        Generative Tile Refine ......... img2img per tile; shapes are locked to the original while they
                                         form, colour and tone afterwards; each tile continues its
                                         finished neighbours instead of being cross-faded with them
        Verify & Repair ................ compares every tile with the original; changed tiles are redrawn
```

SeedVR2 runs only once. A second restoration of already restored pixels stylises them and shows the borders of its attention windows.

## What we tested

All on an RTX 3090, on crops of a detailed digital painting, at 4x. Difference is against the original after shrinking back (lower is closer); sharpness is edge energy (higher is sharper).

| Method | Difference | Sharpness | Result |
|---|---|---|---|
| **SeedVR2 restoration (default)** | 0.018 | 9.1 | Sharp, same face, marks and embroidery; nothing invented |
| SeedVR2 + Z-Image detail 0.3 | 0.033 | 8.5 | Softer, some repainting |
| 4x-UltraSharp + Z-Image base img2img | 0.036–0.047 | 11–14 | Sharp but harsh; invents freckles, changes shapes, translucent overlays |
| 4xNomos8kDAT + any of 7 detail models | 0.034–0.037 | 2–7 | Z-Image base, Qwen-Image 2.1, Flux 3 Klein base, Mage Flow, Ernie Image, Moss base stay soft; Chroma1-HD turns the painting into flat vector art |

On the whole 941×1672 painting at 4x: 2 minutes, difference 0.014. The earlier img2img pipeline took 22 minutes, difference 0.032, with ghost overlays.

Findings that shaped the design:

- Ghosting came from blending two different pictures: a redrawn tile corrected afterwards, or two neighbouring tiles cross-faded. Averaging several restorations doubles thin lines the same way.
- The detail models did not add sharpness. Output sharpness followed the canvas, and stronger redraw made tiles softer.
- Tile prompts cause inventions. A prompt that mentions freckles gets freckles.

## Nodes

| Node | What it does |
|---|---|
| **Generative Upscale** | Everything in one node: set `scale`, connect SeedVR2, run. `detail` above 0 adds the generative pass and needs the vision model and a detail model. Outputs the image, the stretched original for the slider, and a report. |
| **Restore Tiles (SeedVR2)** | SeedVR2 over tiles of an already resized image, so any size fits in memory. |
| **Analyze Image (VLM)** | Reads the whole picture once. Set `scene_width_m` for close-ups so deeper passes describe the right scale. |
| **Tile Prompts (VLM)** | Overlapping tile grid. The VLM sees the tile and the whole picture with the tile outlined, and may only name what is visible in the tile. Tiles with faces or text are redrawn more gently. |
| **Generative Tile Refine** | Redraws each tile with its own prompt, with the structure lock and seam-keeping described above. Works with any MODEL/CLIP/VAE. |
| **Verify & Repair** | Colour check plus a VLM check ("same objects, faces, text?") for every tile. Failed tiles are redrawn inside a kept border, with a new seed and lower denoise. A repair is kept only if it does not make the tile worse. |

## Models

All are loaded with ComfyUI core nodes.

| File | Folder | Needed for |
|---|---|---|
| `seedvr2_7b_int8_convrot.safetensors` | `models/diffusion_models` | always |
| `seedvr2_ema_vae_fp16.safetensors` | `models/vae` | always |
| `z_image_bf16.safetensors` (Z-Image base) | `models/diffusion_models` | detail pass |
| `qwen_3_4b.safetensors` (Load CLIP, type `lumina2`) | `models/text_encoders` | detail pass |
| `ae.safetensors` | `models/vae` | detail pass |
| `qwen3vl_8b_int8_convrot.safetensors` (Load CLIP, type `stable_diffusion`) | `models/text_encoders` | detail pass |

## Limits

- Up to 4x the detail is restored from what the image holds. Beyond 4x there is no more real information: with `detail` at 0 the image is only resized further, and with `detail` above 0 the texture is generated and softer.
- On line-heavy art SeedVR2 can over-draw very thin strands into wiry lines.
- The detail pass takes about 50 s per 1024 px tile; restoration about 3 s.

`GAP-Generative-Upscale-With-Detail.json` has the detail models wired up.

No extra Python dependencies. Everything runs locally.

© Geekatplay Studio - Vladimir Chopine. MIT license.
