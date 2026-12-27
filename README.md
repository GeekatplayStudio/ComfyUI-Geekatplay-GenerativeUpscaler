# Geekatplay Generative Upscaler

**Geekatplay Studio - Vladimir Chopine** · https://www.geekatplay.com

An upscaler for ComfyUI that makes an image many times larger and keeps it the same picture.
Set one number, **scale**, and the image comes out that many times larger and sharp, with the same colours, tone, composition, people and objects.
A **creativity** slider lets it invent richer detail of its own, and an optional **style image** gives the result its look and colours.
A before/after slider shows where detail was added.

![Before and after: 256 px painting upscaled 8x to 2048 px](docs/before_after.jpg)

## Quick start

1. Open a workflow from `example_workflows/`:
   - `GAP-Generative-Upscale.json` for up to 4x: fast and faithful.
   - `GAP-Generative-Upscale-Beyond-4x.json` for 8x, 16x and more.
   - `GAP-Generative-Upscale-Creative.json` for a creative upscale, optionally in the style of another image.
2. Load your image and set **scale (x times larger)** on the *Generative Upscale* node. Final size = original size × scale, exactly.
3. Run, then drag the slider on **Before / After**: the original stretched to the new size on one side, the result on the other.
   The slider is ComfyUI's *Compare Images* node and needs Nodes 2.0.

### Beyond 4x

![GAP-Generative-Upscale-Beyond-4x workflow after an 8x run](docs/workflow_beyond_4x.png)

### Up to 4x

![GAP-Generative-Upscale workflow](docs/workflow_4x.png)

### Creative

![GAP-Generative-Upscale-Creative workflow after a 2x run with a style image](docs/workflow_creative.png)

Run as shown: 512 → 1024 px (2x), creativity 0.5, style strength 0.5. Set style strength to 0 to use no style image.

## Creativity and style

**creativity** (0 to 1, default 0) sets how much the model invents. At 0 the picture is only restored and enlarged, as before. Above 0 the VLM writes one prompt for the whole picture and Z-Image redraws it once at about one megapixel, more freely the higher the value (denoise 0.35 to 0.7, tile ControlNet at full strength). The VLM then checks that the same people, objects and poses are still there; if not, the picture is redrawn once more at half the strength. The upscale starts from that redrawn picture, so creativity costs one render whatever the final size is. It needs the detail models even at 2x.

![Creativity 0, 0.5 and 1 on a 2x upscale, crops at 100 %](docs/creativity.jpg)

**style_image** and **style_strength** (0 to 1; 0 ignores the image) give the result the look of another picture:

1. The colours of the original move towards the style image (core *Transfer Color*, `mkl_lab`, at 0.6 × strength).
2. The VLM describes the style image's medium and finish, and writes one prompt for the original drawn in that style.
3. Z-Image redraws the whole picture once in that style at about one megapixel, freer the higher the strength (denoise 0.35 to 0.7, ControlNet 1 to 0.8). With creativity set as well, the higher of the two sets the denoise.
4. The upscale then runs on that picture. Past 4x every tile is prompted in the style from strength 0.5 up.

![The same 2x upscale without a style and with two style images (inset)](docs/style.jpg)

Bypass the photo texture LoRA when the style is a painting or illustration.

## Results

256 × 256 crop of a digital painting, 8x to 2048 × 2048 with `GAP-Generative-Upscale-Beyond-4x.json` as shipped. Each pair: the original stretched (left) and the result (right), at 100 %.

![Skin and hair](docs/detail_face.jpg)
![Silk with a printed pattern](docs/detail_cloth.jpg)
![Hair against the background](docs/detail_hair.jpg)

## How it works

```
original ─► creativity above 0 or a style image: the VLM writes a prompt, Z-Image redraws the whole
            picture once at about one megapixel, and everything below starts from that picture
        ─► level 1, up to 4x: resize, then SeedVR2 restores the canvas tile by tile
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

Up to 4x the original still holds the information, and SeedVR2 restores it without redrawing. It runs only once: a second restoration of already restored pixels stylises them and shows the borders of its attention windows.

Past 4x nearly every pixel is new. The picture cannot be true there; it can only be convincing and agree with the level above at every zoom step. That is what each level is held to and checked for.

## Speed

RTX 3090, 256 → 2048 px (8x): 9 tiles on the 2048 px level, about 20 minutes (27 minutes at the previous 30 steps). Up to 4x: about 2 minutes for 941 × 1672 → 3764 × 6688 px (45 seconds in the latest run). Creative or styled runs add one whole-picture render (about 75 seconds of sampling) plus loading Z-Image, its text encoder and the ControlNet: 3.5 to 6 minutes in total for 2048 → 2458 px at creativity 1, where redrawing every tile took 19 minutes in 0.4.0. Most of what remains is model loading, which depends on free RAM and disk speed. Times were measured with other jobs sharing the GPU.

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

**Creativity and style**, fisherman photo 512 → 1024 px:

| Setting | Result |
|---|---|
| **One redraw of the whole picture at about 1 MP, ControlNet 1.0, denoise 0.35 to 0.7 (used)** | Clean, visibly redrawn, plain backdrop stays plain; one render |
| The same redraw with the ControlNet at 0.6 | A plain grey backdrop became a camouflage pattern, the face drifted |
| Redrawing every tile of the enlarged canvas with a weaker ControlNet and a wider lock (0.4.0) | 9 tiles and 3 repairs for 2048 → 2458 px, 19 minutes; plaster texture on a plain backdrop |
| Style only in the tile prompts, tiles held to the photograph | Engraved hatching on rock and cloth, blotchy red face |
| **Style redraw of the whole picture first (used)** | A coherent illustration of the same scene |
| Style redraw at denoise 0.8, control 0.5 | Posterised blotches |
| Colour transfer `reinhard_lab`, or `mkl_lab` at full strength | Skin takes the dominant colour of the style image |
| Style description that names what the style image shows | Its cherry blossom particles appeared over the sea |

Findings that shaped the design:

- Ghosting came from blending two different pictures: a redrawn tile corrected afterwards, or two neighbouring tiles cross-faded. Averaging several restorations doubles thin lines the same way.
- The model draws as soft as it is allowed to. The prompt has to ask for the real surface of each material, and the negative prompt has to name softness.
- Tile prompts cause inventions. A prompt that mentions freckles gets freckles, so the VLM lists the materials it sees in the tile first and describes only those.

## Nodes

| Node | What it does |
|---|---|
| **Generative Upscale** | Everything in one node: set `scale`, connect SeedVR2, run. Past 4x, and for creativity above 0 or a style image, it also needs the VLM, Z-Image with its text encoder and VAE, and the tile ControlNet; without them it only resizes past 4x and skips creativity and style, with a line in the report. Outputs the image, the stretched original for the slider, and a report. |
| **Restore Tiles (SeedVR2)** | SeedVR2 over tiles of an already resized image, so any size fits in memory. |
| **Analyze Image (VLM)** | Reads the whole picture once. Set `scene_width_m` for close-ups so deeper levels describe the right scale. An optional style image is described here for the tile prompts. |
| **Tile Prompts (VLM)** | Overlapping tile grid. The VLM sees the tile and the whole picture with the tile outlined, and may only name what is visible in the tile. |
| **Generative Tile Refine** | One zoom level: redraws each tile of an enlarged image with its own prompt, held by the tile ControlNet and the lock, continuing finished neighbours. |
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

## Limits

- Past 4x the texture is generated. It agrees with the level above but is not the true detail of the scene.
- On line-heavy art SeedVR2 can over-draw very thin strands into wiry lines.
- A few very thin straight hairs can appear over dark backgrounds past 4x.
- Creativity and style redraw the picture at about one megapixel. A larger original loses its own finest detail there, and SeedVR2 restores the redrawn picture to the final size.
- Past 4x, Verify & Repair checks each level against the level above, which is the redrawn picture when creativity or a style is used.
- Styles can lay strong warm shading over skin.
- At creativity 1 people and objects stay in place, but faces and small details are drawn anew and can differ from the original.
- Saved workflows from 0.3 store creativity as a word; open the current example workflows instead.
- Tested mainly on one detailed digital painting and one photograph.

No extra Python dependencies. Everything runs locally.

© Geekatplay Studio - Vladimir Chopine. MIT license.
