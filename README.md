# Geekatplay Generative Upscaler

**Geekatplay Studio - Vladimir Chopine** · https://www.geekatplay.com

An upscaler for ComfyUI that makes an image many times larger and keeps it the same picture.
Set one number, **scale**, and the image comes out that many times larger and sharp, with the same colours, tone, composition, people and objects.
A **creativity** slider lets it invent richer detail of its own, either faithfully or, in **reimagine** mode, as freely as Magnific. An optional **style image** gives the result its look and colours, and a **quality** slider trades speed for detail.
A before/after slider shows where detail was added.

![Before and after: 256 px painting upscaled 8x to 2048 px](docs/before_after.jpg)

## Quick start

1. Open a workflow from `example_workflows/`:
   - `GAP-Generative-Upscale.json` for up to 4x: fast and faithful.
   - `GAP-Generative-Upscale-Beyond-4x.json` for 8x, 16x and more.
   - `GAP-Generative-Upscale-Creative.json` for a creative upscale with Z-Image, optionally in the style of another image.
   - `GAP-Generative-Upscale-Creative-Qwen-Image.json` and `GAP-Generative-Upscale-Creative-Flux3-Klein.json`: the same with Qwen Image 2.1 or Flux.3 Klein base as the detail model.
2. Load your image and set **scale (x times larger)** on the *Generative Upscale* node. Final size = original size × scale, exactly.
   In the Creative workflows also set **creativity** and **mode** (faithful or reimagine). **quality** trades speed for detail in every workflow.
3. Run, and watch the tiles being assembled in the view on *Generative Upscale*: the tile grid with its overlap zones (orange), each tile from its first sampling steps to finished.
4. Drag the slider on **Before / After**: the original stretched to the new size on one side, the result on the other.
   The slider is ComfyUI's *Compare Images* node and needs Nodes 2.0.

### Beyond 4x

![GAP-Generative-Upscale-Beyond-4x workflow after an 8x run](docs/workflow_beyond_4x.png)

### Up to 4x

![GAP-Generative-Upscale workflow](docs/workflow_4x.png)

### Creative

![GAP-Generative-Upscale-Creative workflow after a 2x run with a style image](docs/workflow_creative.png)

The workflow ships with creativity 0.5 and style strength 0.5. Set style strength to 0 to use no style image.

Creativity and the style image need a detail model. `GAP-Generative-Upscale.json` has none, so it stops with a message when creativity is above 0.

## Mode: faithful or reimagine

**mode** sets what creativity does:

- **faithful** (default): new fine texture only. Shapes, faces, text and colours stay those of the original.
- **reimagine**: the picture is redrawn more freely, like Magnific. The composition and colours stay; rock, foliage, cloth and small objects are drawn anew. The VLM writes one rich description of the whole picture, every tile starts from a noisier picture (denoise 0.35 to 0.65), only shapes larger than 3 times the usual lock come from the restore, and the tile ControlNet weakens as creativity rises. 0.5 is a good start; 1 invents the most.

![The same 2x upscale in faithful mode and in reimagine mode at 0.6 and 1 (Z-Image), crops at 100 %](docs/reimagine.jpg)

Z-Image reimagines the most crisply. Qwen Image stays closer to the original and at 1 adds haze rather than new rock. In reimagine faces and lettering can change: use faithful for portraits and text.

## Quality

**quality** (0 to 1, default 0.5) trades speed for detail. It scales the sampling steps and the tile overlap set under *Advanced* by 0.5 + quality: 0 runs half the steps with half the overlap, 1 runs 1.5 times the steps with 1.5 times the overlap. On an RTX 3090, 2688 × 1512 → 5376 × 3024 px with Qwen Image at creativity 0.6 took 3.0 min at quality 0, 4.7 min at 0.5 and 8.2 min at 1. At 0 fine texture is a little grainier; at 1 needles and cracks are crisper. Model loading and the VLM take the same time at every setting, so small images gain less.

## Choosing the detail model

The detail model is a regular **MODEL**, **CLIP** and **VAE** from the core loaders, so any image model can draw the detail: swap the three loaders, then set **steps** and **cfg** under *Advanced*. A tile ControlNet is optional: `model_patch` takes the Z-Image tile patch, `control_net` a regular one such as the SDXL tile ControlNet. Without one the frequency lock alone holds the shapes; a wider **lock_radius** gives the model more room for its own detail.

Tested on a 2x landscape at creativity 0.6, RTX 3090:

| Detail model | Workflow settings | Time (6 tiles) | Result |
|---|---|---|---|
| Qwen Image 2.1 bf16 | steps 25, cfg 1, lock_radius 6 | 2.7 min | Most natural: rock, needles and grass look photographed |
| Z-Image base bf16 + tile patch + photo LoRA | steps 20, cfg 4, lock_radius 1.5 | 3.7 min | Crisp; rock gets a slightly painted, swirly grain |
| Flux.3 Klein base int8 | steps 20, cfg 4, lock_radius 3 | 2 min | Crisp needles; rock a little pebbly |
| Chroma1-HD fp8 | steps 26, cfg 3.5, beta scheduler, AuraFlow shift 1 | 3 min | Crisp rock cracks, close to the restore |
| SDXL base + SDXL tile ControlNet | steps 30, cfg 6, dpmpp_2m karras | 3.6 min | Crisp, with a slightly drawn look |

Turbo and other distilled models work as well but give flatter texture.

## Creativity and style

**creativity** (0 to 1, default 0) sets how much new texture the model draws. At 0 the picture is only restored and enlarged. Above 0, after the restore, the detail model draws over the restored picture tile by tile at its full size, starting from that picture rather than from noise (denoise 0.15 to 0.45). Every tile starts from the restored picture, not from the result of the tiles before it. A frequency lock keeps everything coarser than 1.5 to 4.5 px from the restore, so shapes, faces, text and colours stay where they are and only fine texture is new. The VLM writes one prompt for all tiles: the medium and the fine structure of each material. It needs the detail models even at 2x.

![Creativity 0, 0.4 and 1 on a 2x upscale of a landscape, crops at 100 %](docs/creativity.jpg)

**style_image** and **style_strength** (0 to 1; 0 ignores the image) give the result the look of another picture:

1. The colours of the original move towards the style image (core *Transfer Color*, `mkl_lab`, at 0.6 × strength).
2. The VLM describes the style image's medium and finish, and the creative pass draws its texture in that finish. With creativity set as well, the higher of the two sets the amount.

A style changes colours and finish, not shapes: a photograph stays a photograph of the same scene.

![A 2x upscale with a bright chibi figure as the style image: same shapes, its lighter palette](docs/style.jpg)

Bypass the photo texture LoRA when the style is a painting or illustration.

## Results

256 × 256 crop of a digital painting, 8x to 2048 × 2048 with `GAP-Generative-Upscale-Beyond-4x.json` as shipped. Each pair: the original stretched (left) and the result (right), at 100 %.

![Skin and hair](docs/detail_face.jpg)
![Silk with a printed pattern](docs/detail_cloth.jpg)
![Hair against the background](docs/detail_hair.jpg)

## How it works

```
original ─► level 1, up to 4x: resize, then SeedVR2 restores the canvas tile by tile; only detail finer
            than 0.4 original pixels is kept from it, everything coarser comes from the plain enlargement
        ─► creativity above 0 or a style image: the detail model draws new fine texture over every tile of
            level 1, held to its shapes and colours
        ─► every further level, up to 2x each: resize, then
        Analyze + Tile Prompts (VLM) ... a prompt per tile that names the materials in it and how
                                         their real surface looks this close
        Generative Tile Refine ......... Z-Image draws each tile from noise. The tile ControlNet makes it
                                         draw what the level above shows there, and a lock takes colour,
                                         tone and shapes from that level while the tile forms. Each tile
                                         continues its finished neighbours instead of being cross-faded
        Verify & Repair ................ shrinks every tile back and compares it with the level above,
                                         then the VLM checks it; tiles that no longer agree are redrawn
```

Up to 4x the original still holds the information, and SeedVR2 restores it without redrawing. On a sharp, already large original SeedVR2 redraws mid-sized shapes as stripes and hatching (slopes, shorelines), so the result takes only its finest detail. It runs only once: a second restoration of already restored pixels stylises them and shows the borders of its attention windows.

Past 4x nearly every pixel is new. The picture cannot be true there; it can only be convincing and agree with the level above at every zoom step. That is what each level is held to and checked for.

## Speed

RTX 3090, 256 → 2048 px (8x): 9 tiles on the 2048 px level, about 20 minutes (27 minutes at the previous 30 steps). Up to 4x: about 2 minutes for 941 × 1672 → 3764 × 6688 px (45 seconds in the latest run). Creativity adds one Z-Image pass per 1024 px tile of the restored picture, about 20 seconds each at creativity 0.4, plus loading Z-Image, its text encoder and the ControlNet: 9.6 minutes in total for 2688 × 1512 → 5376 × 3024 px (24 tiles), 3 to 5 minutes for a 2 megapixel result. Most of what remains is model loading, which depends on free RAM and disk speed. Times were measured with other jobs sharing the GPU.

What changed, at the same quality:

- **20 steps instead of 30.** A full 8x run at 20 steps measured the same as at 30 (sharpness 9.9 vs 9.8, difference 0.018 for both, finest-detail energy 2.6 vs 2.5); 16 steps starts to blur the weave. A third less sampling time.
- **Prompts are encoded before sampling starts**, so the text encoder is not swapped in and out between tiles.
- **The structure lock blurs its reference once per tile** instead of at every step.

What was tried and rejected: four larger 1088 px tiles instead of nine 1024 px tiles was about twice as fast but clearly softer on cloth (fabric sharpness 13.6 vs 21.3), so the tile grid stays as it is.

## What we tested

Difference is against the original after shrinking back (lower is closer). Sharpness is edge energy (higher is sharper).

**Up to 4x**, crops of a detailed digital painting:

| Method | Difference | Sharpness | Result |
|---|---|---|---|
| **SeedVR2 restoration (used)** | 0.018 | 9.1 | Sharp, same face, marks and embroidery; nothing invented |
| 4x-UltraSharp + Z-Image base img2img | 0.036–0.047 | 11–14 | Harsh; invents freckles, changes shapes, translucent overlays |
| 4xNomos8kDAT + 7 detail models | 0.034–0.037 | 2–7 | Soft, or flat vector art (Chroma1-HD) |

**Each level past 4x**, sharpness on face / cloth / hair tiles (plain resize: 2.4 / 1.9 / 1.9):

| Method | Sharpness | Result |
|---|---|---|
| **Z-Image base bf16 + Tile ControlNet + lock + material prompts + photo LoRA 0.6 (used)** | 6.1 / 9.7 / 9.2 | Woven cloth, natural skin, fine hair strands |
| Same without the LoRA | 7.1 / 7.4 / 8.5 | Weaker weave, slight crackle on skin |
| Z-Image int8 instead of bf16 | 4.6 / 6.5 / 8.5 | Smoother skin, less pore texture |
| Prompts with style words ("soft, painterly") | 1.5–1.9 | Softer than a plain resize |
| ControlNet below 1.0 or released early | – | Invents stray hairs |
| SeedVR2 a second time | – | Stipple patterns, square window borders |
| SUPIR v0Q | 4.0 / 3.9 / 3.3 | Soft, no weave |
| PiD decoder | 6.2 / 5.0 / 5.3 | Crackled skin, no weave |
| 16 steps | 6.0 / 9.2 / 9.1 | Weave starts to blur; 20 is the lowest that matches 30 |
| Four 1088 px tiles instead of nine 1024 px tiles on 2048 px | – | About twice as fast, clearly softer cloth |

**Creativity and style**, fisherman photo 512 → 1024 px and a 2688 × 1512 landscape at 2x:

| Setting | Result |
|---|---|
| **Detail drawn over the restored picture at full size, from that picture, denoise 0.15 to 0.45, lock 1.5 to 4.5 px (used)** | Same trees, shoreline, text and face; new fine texture; cleans up SeedVR2's stripes |
| One redraw of the whole picture at about 1 MP before the restore (previous version) | A 2688 px landscape was shrunk to 1365 px first: brush-stroke smears, trees and shore lost their shape; a 4x run became a 7.9x chain of 2 h 22 min |
| The same redraw with the ControlNet at 0.6 | A plain grey backdrop became a camouflage pattern, the face drifted |
| Redrawing every tile of the enlarged canvas from noise with a weaker ControlNet and a wider lock (0.4.0) | 9 tiles and 3 repairs for 2048 → 2458 px, 19 minutes; plaster texture on a plain backdrop |
| SeedVR2 output kept whole on a sharp 2688 px photo | Diagonal stripes on slopes, hatched shorelines, patterned cliffs |
| Colour transfer `reinhard_lab`, or `mkl_lab` at full strength | Skin takes the dominant colour of the style image |
| Style description that names what the style image shows | Its cherry blossom particles appeared over the sea |

Findings that shaped the design:

- Ghosting came from blending two different pictures: a redrawn tile corrected afterwards, or two neighbouring tiles cross-faded. Averaging several restorations doubles thin lines the same way.
- The model draws as soft as it is allowed to. The prompt has to ask for the real surface of each material, and the negative prompt has to name softness.
- Tile prompts cause inventions. A prompt that mentions freckles gets freckles, so the VLM lists the materials it sees in the tile first and describes only those.

## Nodes

| Node | What it does |
|---|---|
| **Generative Upscale** | Everything in one node, with a live view of the tiles being assembled: set `scale`, connect SeedVR2, run. Past 4x, and for creativity above 0 or a style image, it also needs the VLM and a detail model with its text encoder and VAE, plus an optional tile ControlNet; without them it only resizes past 4x, and stops with a message when creativity or a style image is set. `mode` and `quality` are described above. Outputs the image, the stretched original for the slider, and a report. |
| **Restore Tiles (SeedVR2)** | SeedVR2 over tiles of an already resized image, so any size fits in memory. |
| **Analyze Image (VLM)** | Reads the whole picture once. Set `scene_width_m` for close-ups so deeper levels describe the right scale. An optional style image is described here for the tile prompts. |
| **Tile Prompts (VLM)** | Overlapping tile grid. The VLM sees the tile and the whole picture with the tile outlined, and may only name what is visible in the tile. |
| **Generative Tile Refine** | One zoom level: redraws each tile of an enlarged image with its own prompt, held by the lock and an optional tile ControlNet, continuing finished neighbours. |
| **Verify & Repair** | Shrinks each tile back to the image it was enlarged from and compares, then a VLM check ("same objects, faces, text?"). Failed tiles are redrawn inside a kept border with a new seed. A repair is kept only if it does not make the tile worse. |

## Models

All are loaded with ComfyUI core nodes.

| File | Folder | Needed for |
|---|---|---|
| `seedvr2_7b_int8_convrot.safetensors` | `models/diffusion_models` | always |
| `seedvr2_ema_vae_fp16.safetensors` | `models/vae` | always |
| `z_image_bf16.safetensors` (Z-Image base) | `models/diffusion_models` | past 4x |
| `Z-Image-Fun-Controlnet-Tile-2.1.safetensors` (Load Model Patch) | `models/model_patches` | past 4x |
| `qwen_3_4b.safetensors` (Load CLIP, type `lumina2`) | `models/text_encoders` | past 4x |
| `ae.safetensors` | `models/vae` | past 4x |
| `qwen3vl_8b_int8_convrot.safetensors` (Load CLIP, type `stable_diffusion`) | `models/text_encoders` | past 4x |
| `lenovo_zimagebase.safetensors`, [Lenovo UltraReal, Z-Image base version](https://civitai.com/models/1662740) | `models/loras` | past 4x, optional |

The LoRA gives cloth a clearer weave and skin a calmer texture. Bypass it in the workflow for a more painterly look.

For the other creative workflows, in place of the Z-Image files:

| File | Folder | Workflow |
|---|---|---|
| `qwen_image_2.1_bf16.safetensors` | `models/diffusion_models` | Qwen Image |
| `qwen_image_2.1_vae_bf16.safetensors` | `models/vae` | Qwen Image |
| `qwen3vl_8b_int8_convrot.safetensors` (Load CLIP, type `qwen_image`) | `models/text_encoders` | Qwen Image |
| `flux3_image_klein_base_int8_convrot.safetensors` | `models/diffusion_models` | Flux.3 Klein |
| `flux2-vae.safetensors` | `models/vae` | Flux.3 Klein |
| `qwen3vl_4b_int8_convrot.safetensors` (Load CLIP, type `flux3`) | `models/text_encoders` | Flux.3 Klein |

## Limits

- Past 4x the texture is generated. It agrees with the level above but is not the true detail of the scene.
- On line-heavy art SeedVR2 can over-draw very thin strands into wiry lines.
- A few very thin straight hairs can appear over dark backgrounds past 4x.
- A style changes colours and finish only; it cannot turn a photograph into an illustration.
- Creativity costs one detail model pass per 1024 px tile of the first level, so it grows with the output size.
- In faithful mode creativity adds texture; it does not redraw the picture. Reimagine redraws it, and at 1 cliffs, trees and small objects can change shape.
- Styles can lay strong warm shading over skin.
- Saved workflows from 0.3 store creativity as a word; open the current example workflows instead.
- Tested mainly on one detailed digital painting and one photograph.

No extra Python dependencies. Everything runs locally.

© Geekatplay Studio - Vladimir Chopine. MIT license.
