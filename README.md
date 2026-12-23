# Geekatplay Generative Upscaler

**Geekatplay Studio - Vladimir Chopine** · https://www.geekatplay.com

A generative upscaler for ComfyUI that understands the picture.
Set one number, **scale**, and the image comes out that many times larger, with new, believable fine detail.
Zoomed out, the result looks the same as the original: same colours, tone, composition, people and objects.
Zoomed in, it shows detail that was never in the pixels: pores, single hairs, knit fibres, stone grain.

## Quick start

1. Open `example_workflows/GAP-Generative-Upscale.json`.
2. Load your image and set **scale (x times larger)** on the *Generative Upscale* node: 2, 3, 4, 8, 16...
   Final size = original size × scale, exactly.
3. Run.

## How it works

```
original ─► Analyze (VLM): medium, subject, lighting, palette, materials, real-world size
   └─► passes of at most 2x, planned from scale (3x = 1.73x + 1.73x, 16x = 2x four times):
         GAN 4x → resize to the pass size ................ canvas
         Tile Prompts (VLM) .............................. a detail prompt per tile, written from the tile,
                                                           its place in the picture and how much of the
                                                           real world it covers at this zoom level
         Generative Tile Refine .......................... img2img per tile, then
                                                           - frequency lock: colour/tone/shapes from the original
                                                           - structure guard: where the model changed shapes,
                                                             the clean canvas is used (no ghosts, no new objects)
         Verify & Repair ................................. compares every tile with the original;
                                                           drifted tiles are redrawn more gently
```

## Nodes

| Node | What it does |
|---|---|
| **Generative Upscale** | Everything in one node: set `scale`, connect the models, run. Advanced inputs expose the sampler and lock settings. |
| **Analyze Image (VLM)** | Reads the whole picture once. Set `scene_width_m` for close-ups (for example 0.3 for a hand-sized rock) so deeper passes describe the right scale. |
| **Tile Prompts (VLM)** | Overlapping tile grid at the detail model's native size. The VLM sees the tile and the whole picture with the tile outlined, and may only name what is visible in the tile. Tiles with faces or text are redrawn more gently. |
| **Generative Tile Refine** | Redraws each tile with its own prompt, then applies the frequency lock and the structure guard, and blends with soft overlaps. Works with any MODEL/CLIP/VAE. |
| **Verify & Repair** | Colour check plus a VLM check ("same objects, faces, text?") for every tile. Failed tiles are redrawn with a new seed and lower denoise, up to the round limit. A repair is kept only if it does not make the tile worse. Outputs a report. |

The last four are the building blocks of *Generative Upscale*. `GAP-Generative-Upscale-Advanced-2-Pass.json` wires them up pass by pass, for when you want to inspect or tweak each stage.

## Models

All are loaded with ComfyUI core nodes.

| File | Folder | Loader |
|---|---|---|
| `z_image_bf16.safetensors` (Z-Image, the base model, **not** turbo) | `models/diffusion_models` | Load Diffusion Model |
| `qwen_3_4b.safetensors` | `models/text_encoders` | Load CLIP, type `lumina2` |
| `ae.safetensors` | `models/vae` | Load VAE |
| `qwen3vl_8b_int8_convrot.safetensors` | `models/text_encoders` | Load CLIP, type `stable_diffusion` |
| `4x-UltraSharp.pth` | `models/upscale_models` | Load Upscale Model |

Why Z-Image base: in a side-by-side test of the same tile at 4x, on an RTX 3090 (24 GB):

| Model | Difference from the original (lower is better) | Notes |
|---|---|---|
| Flux 2 dev (32B) | 0.030 | Most faithful, but it does not fit in 24 GB: 15–25 min per tile |
| **Z-Image base** | 0.036 | Natural skin and hair, keeps the person; about 50 s per tile |
| Qwen-Image 2.1 | 0.040 | Strong detail, but tends to add small objects |
| Z-Image Turbo | 0.041 | Fast (5 s per tile), but restyles hair and faces |

Any other model works too. For a turbo model, set steps 8 and cfg 1.

## Tips

- More invented detail: creativity `inventive`, denoise 0.6. More faithful: `faithful`, denoise 0.45.
- Use the **euler** sampler. SDE samplers paint decorative patterns into textures.
- Increase `overlap` if you ever see a seam.

No extra Python dependencies. Everything runs locally.

© Geekatplay Studio - Vladimir Chopine. MIT license.
