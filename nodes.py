# Geekatplay Studio - Vladimir Chopine - geekatplay.com
import json

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.samplers
import comfy.utils
from comfy_api.latest import io
from comfy_extras.nodes_model_patch import ZImageFunControlnet
from comfy_extras.nodes_textgen import _generate_text
from comfy_extras.nodes_seedvr import SeedVR2Conditioning, SeedVR2PostProcessing, SeedVR2Preprocess
from nodes import VAEDecode, VAEEncode, common_ksampler

from .core import (
    as_bool,
    as_text,
    fit,
    frequency_lock,
    gaussian_blur,
    low_frequency_difference,
    original_region,
    outline_box,
    parse_reply,
    pass_sizes,
    physical_span,
    resize,
    seam_masks,
    tile_grid,
)

CATEGORY = "Geekatplay Studio - Vladimir Chopine/GenerativeUpscaler"

Analysis = io.Custom("GGU_ANALYSIS")
Tiles = io.Custom("GGU_TILES")
ModelPatch = io.Custom("MODEL_PATCH")

VLM_TOOLTIP = "A vision-language model loaded with Load CLIP, for example qwen3vl_8b (type stable_diffusion)."
LOCK_RELEASE = 0.35  # below this noise level the structure lock lets go; held to the end it turns fine detail into hatching
# the model draws as soft as it is allowed to: without these words a level comes out softer than a plain resize
NEGATIVE = "blurry, soft, smooth, out of focus, bokeh, depth of field, airbrushed, low resolution, jpeg artifacts, noise, grain, halftone, text, watermark"

ANALYZE_PROMPT = """Analyze this image for a generative upscaler that will add fine detail without changing it.
Reply with one JSON object only, with these keys:
"summary": one sentence saying what the picture shows,
"medium": photograph, digital painting, 3D render, anime illustration, oil painting, pencil drawing, pixel art or similar,
"style": a few words on the look,
"lighting": a few words,
"palette": the main colours,
"materials": a list of the surfaces and materials that are visible,
"scene_width_m": your estimate of the real-world width of the visible scene in metres, as a number,
"people": true if a person or face is visible,
"text": true if letters, numbers or logos are visible."""

CREATIVITY_RULES = {
    "faithful": "Only describe detail that is clearly implied by what is already there.",
    "balanced": "Describe the natural fine detail a sharp macro photograph of exactly this content would show.",
    "inventive": "Be rich and specific about the micro-structure that belongs in these materials at this scale: grain, weave, pores, wear, fibres.",
}

TILE_PROMPT = """Image 1 is the whole picture; the red box marks one tile. Image 2 is that tile, enlarged and still soft.
The picture: {summary} Lighting: {lighting}. Palette: {palette}.
This tile shows about {span} of the real scene ({magnification:.1f}x larger than the original image).
First list the materials that fill image 2, largest area first; image 1 is only context, so leave out anything that lies outside the red box. Then write a prompt for a diffusion model that will redraw image 2 as if the real thing were photographed in macro: name what is visible, and for each listed material say what it is really made of and what its real surface looks like this close. For example cloth would show its individual threads and weave, skin fine pores, hair soft natural fine strands, wood its grain, stone mineral grains, metal brushing and tiny scratches. These are examples only: describe the materials on your list and no others. {rule}
Every thing you name must be clearly visible in image 2. Never add objects, people or text. Do not mention freckles, moles, scars, droplets, spray, dust, particles, petals, sparkles, stray hairs or other small marks and loose things unless they are clearly visible in image 2. Do not describe composition, framing or camera.
Reply with one JSON object only: {{"materials": ["each material in image 2"], "prompt": "40 to 80 words"}}"""

VERIFY_PROMPT = """Image 1 is a region of a picture. Image 2 is the same region after a generative upscale that should only add fine detail and sharpness.
They are the same if the same objects, people, faces, text, shapes and colours are in the same places. New fine texture and sharper detail are expected and count as the same.
Reply with one JSON object only: {"same": true or false, "problem": "what changed, empty if same", "fix": "a short description of what this region must show, empty if same"}"""


def ask_vlm(clip, prompt, images, max_length, seed, node_id):
    tokens = clip.tokenize(prompt, images=images, min_length=1, thinking=False)
    text = _generate_text(clip, tokens, node_id, do_sample=True, max_length=max_length, temperature=0.4,
                          top_k=40, top_p=0.9, min_p=0.05, repetition_penalty=1.05, presence_penalty=0.0, seed=seed, mtp=True)
    return text.partition("</think>")[2].strip() or text.strip()


def lanczos(image, width, height):
    return comfy.utils.common_upscale(image.movedim(-1, 1), width, height, "lanczos", "disabled").movedim(1, -1).float().cpu().clamp(0, 1)


def check_canvas(image, tiles):
    w, h = tiles["canvas"]
    if image.shape[2] != w or image.shape[1] != h:
        raise ValueError(f"Image is {image.shape[2]}x{image.shape[1]} but the tiles were planned for {w}x{h}. Connect the same canvas that went into Tile Prompts.")


def lock_structure(model, vae, reference, sigma):
    """Clone of `model` whose prediction takes its low frequencies from `reference` while the noise is above LOCK_RELEASE.

    The shapes are settled by then, so the model draws its detail on what is there. Correcting the shapes
    after sampling instead leaves the edges of whatever it invented as translucent ghosts.
    """
    low = gaussian_blur(reference, sigma)

    def post_cfg(args):
        denoised = args["denoised"]
        if args["sigma"].max().item() < LOCK_RELEASE:
            return denoised
        pixels = vae.decode(args["model"].process_latent_out(denoised))[..., :3].float().cpu()
        locked = (pixels + low - gaussian_blur(pixels, sigma)).clamp(0, 1)
        return args["model"].process_latent_in(vae.encode(locked)).to(denoised)

    model = model.clone()
    model.set_model_sampler_post_cfg_function(post_cfg)
    return model


def render_tile(model, patch, vae, init, reference, render, positive, negative, seed, keep):
    """Draw the tile from noise, leaving the `keep` pixels of `init` as they are.

    `reference` is the same region of the enlarged level above. The tile ControlNet makes the model draw that
    content, and the lock takes colour, tone and shapes from it; either one alone repaints or invents.
    """
    h, w = init.shape[1:3]
    pad = (0, -w % 16, 0, -h % 16)
    pixels, reference = (F.pad(t.movedim(-1, 1), pad, mode="replicate").movedim(1, -1) for t in (init, reference))
    (latent,) = VAEEncode().encode(vae, pixels)
    if keep.any():
        latent["noise_mask"] = F.pad(1.0 - keep[None, None].float(), pad, mode="replicate")
    (model,) = ZImageFunControlnet().diffsynth_controlnet(model, patch, vae, image=reference, strength=render["control"])
    model = lock_structure(model, vae, reference, render["sigma"])
    (samples,) = common_ksampler(model, seed, render["steps"], render["cfg"], render["sampler_name"], render["scheduler"], positive, negative, latent)
    (decoded,) = VAEDecode().decode(vae, samples)
    return frequency_lock(decoded[..., :3].float().cpu(), reference, render["sigma"], 1.0)[:, :h, :w]


def restore(model, vae, image, tile_size, overlap, seed):
    """Sharpen the resized canvas tile by tile with SeedVR2, which restores what is there without redrawing it."""
    h, w = image.shape[1:3]
    canvas = image[..., :3].float().cpu().clone()
    done = torch.zeros((h, w), dtype=torch.bool)
    boxes = tile_grid(w, h, tile_size, overlap)
    pbar = comfy.utils.ProgressBar(len(boxes))
    for box in boxes:
        comfy.model_management.throw_exception_if_processing_interrupted()
        x0, y0, x1, y1 = box
        crop = canvas[:, y0:y1, x0:x1]
        (latent,) = VAEEncode().encode(vae, SeedVR2Preprocess.execute(crop).result[0])
        positive, negative = SeedVR2Conditioning.execute(model, latent).result
        (samples,) = common_ksampler(model, seed, 1, 1.0, "euler", "simple", positive, negative, latent)
        (decoded,) = VAEDecode().decode(vae, samples)
        out = SeedVR2PostProcessing.execute(decoded, crop, "lab").result[0].float().cpu()
        _, weight = seam_masks(done[y0:y1, x0:x1], box, w, h, max(1, overlap // 2))
        canvas[:, y0:y1, x0:x1] = crop + weight[None, :, :, None] * (out - crop)
        done[y0:y1, x0:x1] = True
        pbar.update(1)
    return canvas


def analyze(vlm, image, notes, scene_width_m, max_length, seed, node_id):
    prompt = ANALYZE_PROMPT + (f"\nFacts from the user: {notes.strip()}" if notes.strip() else "")
    reply = ask_vlm(vlm, prompt, [fit(image[:1], 768)], max_length, seed, node_id)
    data = parse_reply(reply)
    try:
        width = float(data.get("scene_width_m") or 0)
    except (TypeError, ValueError):
        width = 0.0
    return {
        "summary": as_text(data.get("summary")) or reply[:300].strip(),
        "medium": as_text(data.get("medium")) or "photograph",
        "style": as_text(data.get("style")),
        "lighting": as_text(data.get("lighting")),
        "palette": as_text(data.get("palette")),
        "materials": as_text(data.get("materials")),
        "scene_width_m": scene_width_m or (width if width > 0 else 2.0),
        "people": as_bool(data.get("people")),
        "text": as_bool(data.get("text")),
        "notes": notes.strip(),
    }


def plan_tiles(vlm, image, original, analysis, tile_size, overlap, creativity, max_length, seed, node_id):
    h, w = image.shape[1:3]
    magnification = w / original.shape[2]
    boxes = tile_grid(w, h, tile_size, overlap)
    thumb = fit(image[:1].float().cpu(), 640)
    thumb_scale = thumb.shape[2] / w
    tiles = []
    lines = [f"{len(boxes)} tiles, magnification {magnification:.2f}x"]
    pbar = comfy.utils.ProgressBar(len(boxes))
    for i, box in enumerate(boxes):
        comfy.model_management.throw_exception_if_processing_interrupted()
        x0, y0, x1, y1 = box
        prompt = TILE_PROMPT.format(summary=analysis["summary"], lighting=analysis["lighting"] or "as in the picture",
                                    palette=analysis["palette"] or "as in the picture", span=physical_span((x1 - x0) / w * analysis["scene_width_m"]),
                                    magnification=magnification, rule=CREATIVITY_RULES[creativity])
        images = [outline_box(thumb, box, thumb_scale), fit(image[:1, y0:y1, x0:x1, :3].float().cpu(), 512)]
        reply = ask_vlm(vlm, prompt, images, max_length, seed + i, node_id)
        data = parse_reply(reply)
        detail = str(data.get("prompt") or "").strip() or f"{analysis['materials']}, fine natural detail"
        tiles.append({"box": box, "prompt": f"{detail} Photorealistic macro photograph, true-to-life material texture, natural detail, 8k."})
        lines.append(f"[{i}] {box}: {detail}")
        pbar.update(1)
    plan = {"canvas": (w, h), "magnification": magnification, "overlap": overlap, "tiles": tiles}
    return plan, "\n".join(lines)


def encode(clip, text):
    return clip.encode_from_tokens_scheduled(clip.tokenize(text))


def refine(model, patch, clip, vae, image, tiles, render):
    """Redraw the enlarged `image` tile by tile, each tile held to what `image` shows there."""
    check_canvas(image, tiles)
    w, h = tiles["canvas"]
    # all prompts first, so the text encoder is not swapped in and out between tiles
    negative = encode(clip, NEGATIVE)
    positives = [encode(clip, tile["prompt"]) for tile in tiles["tiles"]]
    base = image[..., :3].float().cpu()
    canvas = base.clone()
    done = torch.zeros((h, w), dtype=torch.bool)
    pbar = comfy.utils.ProgressBar(len(tiles["tiles"]))
    for i, tile in enumerate(tiles["tiles"]):
        comfy.model_management.throw_exception_if_processing_interrupted()
        x0, y0, x1, y1 = tile["box"]
        keep, weight = seam_masks(done[y0:y1, x0:x1], tile["box"], w, h, max(1, tiles["overlap"] // 2))
        crop = canvas[:, y0:y1, x0:x1]
        out = render_tile(model, patch, vae, crop, base[:, y0:y1, x0:x1], render, positives[i], negative, render["seed"] + i, keep)
        canvas[:, y0:y1, x0:x1] = crop + weight[None, :, :, None] * (out - crop)
        done[y0:y1, x0:x1] = True
        pbar.update(1)
    return canvas, {**tiles, "render": render}


def verify_repair(model, patch, clip, vae, source, image, tiles, max_rounds, difference_threshold, vlm, max_length, node_id):
    """Shrink every tile of `image` back to `source`, the level it was enlarged from, and redraw the ones that no longer agree with it."""
    check_canvas(image, tiles)
    render = tiles["render"]
    w, h = tiles["canvas"]
    image = image.float().cpu().clone()
    source = source[..., :3].float().cpu()
    base = lanczos(source, w, h)
    negative = None
    pending = list(range(len(tiles["tiles"])))
    lines = []
    for round_index in range(max_rounds + 1):
        failed = {}
        pbar = comfy.utils.ProgressBar(len(pending))
        for i in pending:
            comfy.model_management.throw_exception_if_processing_interrupted()
            x0, y0, x1, y1 = tiles["tiles"][i]["box"]
            reference = original_region(source[:1], (x0, y0, x1, y1), tiles["canvas"])
            result = image[:1, y0:y1, x0:x1]
            diff = low_frequency_difference(result, reference)
            if diff > difference_threshold:
                failed[i] = (f"difference {diff:.3f}", "", diff, False)
            elif vlm is not None:
                shown = fit(result, 512)
                reply = ask_vlm(vlm, VERIFY_PROMPT, [resize(reference, shown.shape[2], shown.shape[1]), shown], max_length, render["seed"] + i, node_id)
                data = parse_reply(reply)
                if data and not as_bool(data.get("same", True)):
                    failed[i] = (str(data.get("problem") or "changed"), str(data.get("fix") or "").strip(), diff, True)
            pbar.update(1)
        lines.append(f"round {round_index}: checked {len(pending)}, failed {len(failed)}")
        lines += [f"  [{i}] {reason}" for i, (reason, _, _, _) in failed.items()]
        if not failed or round_index == max_rounds:
            break
        if negative is None:
            negative = encode(clip, NEGATIVE)
        positives = {i: encode(clip, f"{fix}. {tiles['tiles'][i]['prompt']}" if fix else tiles["tiles"][i]["prompt"]) for i, (_, fix, _, _) in failed.items()}
        pending = []
        pbar = comfy.utils.ProgressBar(len(failed))
        for i, (_, _, diff, from_vlm) in failed.items():
            comfy.model_management.throw_exception_if_processing_interrupted()
            tile = tiles["tiles"][i]
            x0, y0, x1, y1 = tile["box"]
            crop = image[:, y0:y1, x0:x1]
            reference = base[:, y0:y1, x0:x1]
            keep, weight = seam_masks(torch.ones(crop.shape[1:3], dtype=torch.bool), tile["box"], w, h, max(1, tiles["overlap"] // 2))
            out = render_tile(model, patch, vae, torch.where(keep[None, :, :, None], crop, reference), reference, render, positives[i], negative,
                              render["seed"] + 7919 * (round_index + 1) + i, keep)
            candidate = crop + weight[None, :, :, None] * (out - crop)
            new_diff = low_frequency_difference(candidate[:1], original_region(source[:1], tile["box"], tiles["canvas"]))
            # a difference failure must improve; a VLM failure may not get noticeably worse
            if new_diff < diff or (from_vlm and new_diff <= diff + 0.01):
                image[:, y0:y1, x0:x1] = candidate
                pending.append(i)
            else:
                lines.append(f"  [{i}] repair kept out: difference {new_diff:.3f} vs {diff:.3f}")
            pbar.update(1)
        if not pending:
            break
    return image, "\n".join(lines)


class AnalyzeImage(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="GGUAnalyzeImage",
            display_name="Analyze Image (VLM) | GAP Generative Upscaler",
            category=CATEGORY,
            description="Reads the whole picture once: medium, subject, lighting, palette, materials and real-world scale. Every tile prompt builds on this.",
            inputs=[
                io.Clip.Input("vlm", tooltip=VLM_TOOLTIP),
                io.Image.Input("image", tooltip="The original image."),
                io.String.Input("notes", multiline=True, default="", tooltip="Optional facts the model should know, for example 'macro photo of granite' or 'keep the logo exact'."),
                io.Float.Input("scene_width_m", default=0.0, min=0.0, max=1e7, step=0.001, tooltip="Real-world width of the scene in metres. 0 = let the model estimate it. Drives how deep each zoom level goes."),
                io.Int.Input("max_length", default=512, min=64, max=4096, advanced=True),
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=io.ControlAfterGenerate.fixed),
            ],
            outputs=[
                Analysis.Output(display_name="analysis"),
                io.String.Output(display_name="report"),
            ],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, vlm, image, notes, scene_width_m, max_length, seed) -> io.NodeOutput:
        analysis = analyze(vlm, image, notes, scene_width_m, max_length, seed, cls.hidden.unique_id)
        return io.NodeOutput(analysis, json.dumps(analysis, indent=2))


class TilePrompts(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="GGUTilePrompts",
            display_name="Tile Prompts (VLM) | GAP Generative Upscaler",
            category=CATEGORY,
            description="Splits the canvas into overlapping tiles and has the VLM write a detail prompt for each one, knowing where the tile sits in the picture and how much of the real world it covers.",
            inputs=[
                io.Clip.Input("vlm", tooltip=VLM_TOOLTIP),
                io.Image.Input("image", tooltip="The enlarged image for this level."),
                io.Image.Input("original", tooltip="The original image, used to work out the magnification."),
                Analysis.Input("analysis"),
                io.Int.Input("tile_size", default=1024, min=256, max=4096, step=64, tooltip="Use the native resolution of the model (1024 for Z-Image)."),
                io.Int.Input("overlap", default=128, min=0, max=1024, step=8, tooltip="Overlap between tiles. Half of it is kept from the finished neighbour as context."),
                io.Combo.Input("creativity", options=list(CREATIVITY_RULES), default="balanced"),
                io.Int.Input("max_length", default=220, min=32, max=2048, advanced=True),
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=io.ControlAfterGenerate.fixed),
            ],
            outputs=[
                Tiles.Output(display_name="tiles"),
                io.String.Output(display_name="report"),
            ],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, vlm, image, original, analysis, tile_size, overlap, creativity, max_length, seed) -> io.NodeOutput:
        plan, report = plan_tiles(vlm, image, original, analysis, tile_size, overlap, creativity, max_length, seed, cls.hidden.unique_id)
        return io.NodeOutput(plan, report)


SAMPLER_INPUTS = [
    io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=io.ControlAfterGenerate.fixed),
    io.Int.Input("steps", default=20, min=1, max=100),
    io.Float.Input("cfg", default=4.0, min=0.0, max=30.0, step=0.1),
    io.Combo.Input("sampler_name", options=comfy.samplers.KSampler.SAMPLERS, default="euler"),
    io.Combo.Input("scheduler", options=comfy.samplers.KSampler.SCHEDULERS, default="simple"),
]
PATCH_TOOLTIP = "Z-Image-Fun-Controlnet-Tile, loaded with Load Model Patch. It makes the model draw what is already in the tile."
CONTROL_TOOLTIP = "Strength of the tile ControlNet. Below 1 the model starts to invent lines and texture of its own."


class GenerativeTileRefine(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="GGUGenerativeTileRefine",
            display_name="Generative Tile Refine | GAP Generative Upscaler",
            category=CATEGORY,
            description="Redraws every tile of an enlarged image with its own prompt. The tile ControlNet and a lock on colour, tone and shapes hold each tile to what the image shows there, and each tile continues its finished neighbours so nothing is cross-faded.",
            inputs=[
                io.Model.Input("model", tooltip="Z-Image base."),
                ModelPatch.Input("model_patch", tooltip=PATCH_TOOLTIP),
                io.Clip.Input("clip", tooltip="Text encoder of the model."),
                io.Vae.Input("vae"),
                io.Image.Input("image", tooltip="The enlarged image the tiles were planned on. Enlarge by 2x or less per level."),
                Tiles.Input("tiles"),
                *SAMPLER_INPUTS,
                io.Float.Input("control", default=1.0, min=0.0, max=2.0, step=0.05, tooltip=CONTROL_TOOLTIP),
                io.Float.Input("lock_radius", default=3.0, min=0.1, max=32.0, step=0.1, tooltip="Lock blur radius in pixels of this image: 1.5 times the enlargement. Everything coarser than this comes from the image, everything finer from the model."),
            ],
            outputs=[
                io.Image.Output(display_name="image"),
                Tiles.Output(display_name="tiles", tooltip="The tiles with the settings they were rendered with, for Verify & Repair."),
            ],
        )

    @classmethod
    def execute(cls, model, model_patch, clip, vae, image, tiles, seed, steps, cfg, sampler_name, scheduler, control, lock_radius) -> io.NodeOutput:
        render = {"seed": seed, "steps": steps, "cfg": cfg, "sampler_name": sampler_name, "scheduler": scheduler, "control": control, "sigma": lock_radius}
        return io.NodeOutput(*refine(model, model_patch, clip, vae, image, tiles, render))


class VerifyRepair(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="GGUVerifyRepair",
            display_name="Verify & Repair | GAP Generative Upscaler",
            category=CATEGORY,
            description="Shrinks every refined tile back and compares it with the image it was enlarged from. Tiles that differ too much or that the VLM finds changed (other objects, faces, text) are redrawn with a new seed, round after round, until they agree or the rounds run out.",
            inputs=[
                io.Model.Input("model", tooltip="Z-Image base."),
                ModelPatch.Input("model_patch", tooltip=PATCH_TOOLTIP),
                io.Clip.Input("clip", tooltip="Text encoder of the model."),
                io.Vae.Input("vae"),
                io.Image.Input("source", tooltip="The image before it was enlarged for this level."),
                io.Image.Input("image", tooltip="The refined image."),
                Tiles.Input("tiles", tooltip="From Generative Tile Refine."),
                io.Int.Input("max_rounds", default=2, min=0, max=8, tooltip="Repair rounds. 0 only checks and reports."),
                io.Float.Input("difference_threshold", default=0.06, min=0.0, max=1.0, step=0.005, tooltip="Mean difference against the source region above which a tile is redrawn."),
                io.Clip.Input("vlm", optional=True, tooltip=VLM_TOOLTIP + " Without it only the difference check runs."),
                io.Int.Input("max_length", default=160, min=32, max=2048, advanced=True),
            ],
            outputs=[
                io.Image.Output(display_name="image"),
                io.String.Output(display_name="report"),
            ],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, model, model_patch, clip, vae, source, image, tiles, max_rounds, difference_threshold, vlm=None, max_length=160) -> io.NodeOutput:
        return io.NodeOutput(*verify_repair(model, model_patch, clip, vae, source, image, tiles, max_rounds, difference_threshold, vlm, max_length, cls.hidden.unique_id))


class RestoreTiles(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="GGURestoreTiles",
            display_name="Restore Tiles (SeedVR2) | GAP Generative Upscaler",
            category=CATEGORY,
            description="Sharpens an already resized image with SeedVR2, tile by tile, so any size fits in memory. It restores what is there and does not redraw it.",
            inputs=[
                io.Model.Input("model", tooltip="SeedVR2 model."),
                io.Vae.Input("vae", tooltip="SeedVR2 VAE."),
                io.Image.Input("image", tooltip="The image resized to the target size."),
                io.Int.Input("tile_size", default=1024, min=256, max=4096, step=64),
                io.Int.Input("overlap", default=128, min=0, max=1024, step=8),
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=io.ControlAfterGenerate.fixed),
            ],
            outputs=[io.Image.Output(display_name="image")],
        )

    @classmethod
    def execute(cls, model, vae, image, tile_size, overlap, seed) -> io.NodeOutput:
        return io.NodeOutput(restore(model, vae, image, tile_size, overlap, seed))


class GenerativeUpscale(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="GGUGenerativeUpscale",
            display_name="Generative Upscale | GAP Generative Upscaler",
            category=CATEGORY,
            description="Makes the image `scale` times larger in one node. The first level, up to 4x, is restored with SeedVR2. Every level after it doubles the size at most and is redrawn tile by tile by Z-Image, each tile with its own prompt, held to the level above and checked against it.",
            inputs=[
                io.Image.Input("image", tooltip="The original image."),
                io.Float.Input("scale", default=4.0, min=1.0, max=128.0, step=0.5, display_name="scale (x times larger)", tooltip="Final size = original size x scale, for example 4 turns 1024 px into 4096 px. The levels are planned automatically."),
                io.Model.Input("restore_model", tooltip="SeedVR2 model. It sharpens the first level (up to 4x) and keeps shapes, faces and colours as they are."),
                io.Vae.Input("restore_vae", tooltip="SeedVR2 VAE."),
                io.Clip.Input("vlm", optional=True, tooltip=VLM_TOOLTIP + " Writes the tile prompts and checks the result. vlm, model, model_patch, clip and vae are only needed past 4x; without them the image is only resized there."),
                io.Model.Input("model", optional=True, tooltip="Z-Image base. It draws the new detail of every level past 4x."),
                ModelPatch.Input("model_patch", optional=True, tooltip=PATCH_TOOLTIP),
                io.Clip.Input("clip", optional=True, tooltip="Text encoder of the model."),
                io.Vae.Input("vae", optional=True, tooltip="VAE of the model."),
                io.Combo.Input("creativity", options=list(CREATIVITY_RULES), default="balanced"),
                io.String.Input("notes", multiline=True, default="", tooltip="Optional facts for the analysis, for example 'macro photo of granite'."),
                io.Float.Input("scene_width_m", default=0.0, min=0.0, max=1e7, step=0.001, tooltip="Real-world width of the scene in metres. 0 = estimated by the VLM."),
                io.Int.Input("verify_rounds", default=2, min=0, max=8, tooltip="Repair rounds per level. 0 only checks and reports."),
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=io.ControlAfterGenerate.fixed),
                io.Int.Input("tile_size", default=1024, min=256, max=4096, step=64, advanced=True),
                io.Int.Input("overlap", default=128, min=0, max=1024, step=8, advanced=True),
                io.Int.Input("steps", default=20, min=1, max=100, advanced=True),
                io.Float.Input("cfg", default=4.0, min=0.0, max=30.0, step=0.1, advanced=True),
                io.Combo.Input("sampler_name", options=comfy.samplers.KSampler.SAMPLERS, default="euler", advanced=True),
                io.Combo.Input("scheduler", options=comfy.samplers.KSampler.SCHEDULERS, default="simple", advanced=True),
                io.Float.Input("control", default=1.0, min=0.0, max=2.0, step=0.05, advanced=True, tooltip=CONTROL_TOOLTIP),
                io.Float.Input("lock_radius", default=1.5, min=0.1, max=16.0, step=0.1, advanced=True, tooltip="Lock blur radius in pixels of the level above. Everything coarser than this comes from that level, everything finer from the model."),
                io.Float.Input("difference_threshold", default=0.06, min=0.0, max=1.0, step=0.005, advanced=True),
            ],
            outputs=[
                io.Image.Output(display_name="image"),
                io.Image.Output(display_name="before", tooltip="The original stretched to the new size, for a before/after comparison."),
                io.String.Output(display_name="report"),
            ],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, image, scale, restore_model, restore_vae, creativity, notes, scene_width_m, verify_rounds, seed, tile_size, overlap, steps, cfg,
                sampler_name, scheduler, control, lock_radius, difference_threshold, vlm=None, model=None, model_patch=None, clip=None, vae=None) -> io.NodeOutput:
        node_id = cls.hidden.unique_id
        original = image[..., :3]
        h, w = original.shape[1:3]
        sizes = pass_sizes(w, h, scale)
        lines = [f"{w}x{h} -> {sizes[-1][0]}x{sizes[-1][1]} ({scale:g}x) in {len(sizes)} level(s): " + ", ".join(f"{a}x{b}" for a, b in sizes)]
        connected = [x is not None for x in (vlm, model, model_patch, clip, vae)]
        generate = len(sizes) > 1 and any(connected)
        if generate:
            if not all(connected):
                raise ValueError("Levels past 4x need vlm, model, model_patch, clip and vae. Connect all five, or none of them to only resize past 4x.")
            analysis = analyze(vlm, original, notes, scene_width_m, 512, seed, node_id)
            lines.append("analysis: " + json.dumps(analysis))
        current = original
        for k, (pw, ph) in enumerate(sizes):
            source = current
            current = lanczos(source, pw, ph)
            if k == 0:  # a second restore of restored pixels stylises them and shows the borders of its attention windows
                current = restore(restore_model, restore_vae, current, tile_size, overlap, seed)
                lines.append(f"--- level 1: {pw}x{ph}, restored")
            elif generate:
                tiles, report = plan_tiles(vlm, current, original, analysis, tile_size, overlap, creativity, 220, seed + 1000 * k, node_id)
                render = {"seed": seed + 1000 * k, "steps": steps, "cfg": cfg, "sampler_name": sampler_name, "scheduler": scheduler,
                          "control": control, "sigma": lock_radius * pw / source.shape[2]}
                refined, tiles = refine(model, model_patch, clip, vae, current, tiles, render)
                current, verify_report = verify_repair(model, model_patch, clip, vae, source, refined, tiles, verify_rounds, difference_threshold, vlm, 160, node_id)
                lines += [f"--- level {k + 1}: {pw}x{ph}, generated", report, verify_report]
            else:
                lines.append(f"--- level {k + 1}: {pw}x{ph}, resized only")
        return io.NodeOutput(current, lanczos(original, *sizes[-1]), "\n".join(lines))


NODES = [GenerativeUpscale, RestoreTiles, AnalyzeImage, TilePrompts, GenerativeTileRefine, VerifyRepair]
