# Geekatplay Studio - Vladimir Chopine - geekatplay.com
import json

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.sample
import comfy.samplers
import comfy.utils
from comfy_api.latest import io
from comfy_extras.nodes_model_patch import ZImageFunControlnet
from comfy_extras.nodes_post_processing import ColorTransfer
from comfy_extras.nodes_textgen import _generate_text
from comfy_extras.nodes_seedvr import SeedVR2Conditioning, SeedVR2PostProcessing, SeedVR2Preprocess
from nodes import VAEDecode, VAEEncode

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

CREATIVITY_RULES = [
    "Describe the natural fine detail a sharp macro photograph of exactly this content would show.",
    "Be rich and specific about the micro-structure that belongs in these materials at this scale: grain, weave, pores, wear, fibres. Plain areas such as open water, sky or a smooth wall stay plain.",
    "Be imaginative: give every material intricate structure of its own, such as a richer weave, deeper grain, weathering or a fine pattern in the surface itself, as a master artist repainting this tile at high resolution would. Plain areas such as open water, sky or a smooth wall stay plain.",
]
STYLED_RULE = "Describe the fine detail that style would show in exactly this content."
CREATIVITY_TOOLTIP = "0 = stay true to the original. Above 0 the whole picture is first redrawn once at about one megapixel, more freely the higher this is, with richer detail and texture of its own; objects, people and poses stay. Needs the detail models."
STYLE_TOOLTIP = "Optional image whose style and colours the result takes on: its palette and tonal range are matched and the whole picture is redrawn once in its medium and finish."
STYLE_STRENGTH_TOOLTIP = "How far the result moves towards the style image; 0 = ignore it. Past 4x every tile is drawn in that style from 0.5 up."

STYLE_PROMPT = """This image is a style reference. Describe its visual style so that another picture can be painted in exactly this style. Describe only how it is drawn. Do not name anything it shows: no objects, people, plants, particles, weather or effects.
Reply with one JSON object only, with these keys:
"medium": photograph, oil painting, watercolour, anime illustration, 3D render, ink drawing or similar,
"style": 10 to 25 words on the brushwork or linework, texture, shading and finish, and nothing else."""

RESTYLE_PROMPT = """Image 1 is a picture. Image 2 is a style reference: {style}.
Write a prompt for a diffusion model that will redraw image 1 in the style of image 2. Name everything visible in image 1, where it is and its colours, with the same people, poses, expressions and composition, then say how the medium, linework, shading and finish of image 2 render it. Do not add anything that is not in image 1 and do not describe the content of image 2.
Reply with one JSON object only: {{"prompt": "60 to 100 words"}}"""

CREATIVE_PROMPT = """Write a prompt for a diffusion model that will redraw this picture with richer detail. Start with its medium, then name everything visible, where it is and its colours, with the same people, poses, expressions and composition, and describe what each material is made of and the fine structure of its surface. Do not add anything that is not in the picture. Plain areas such as a backdrop, sky or a smooth wall stay plain.
Reply with one JSON object only: {{"prompt": "80 to 120 words"}}"""

TILE_PROMPT = """Image 1 is the whole picture; the red box marks one tile. Image 2 is that tile, enlarged and still soft.
The picture: {summary} Lighting: {lighting}. Palette: {palette}.
This tile shows about {span} of the real scene ({magnification:.1f}x larger than the original image).
First list the materials that fill image 2, largest area first; image 1 is only context, so leave out anything that lies outside the red box. Then write a prompt for a diffusion model that will redraw image 2 {look}: name what is visible, and for each listed material {surface}. For example cloth would show its individual threads and weave, skin fine pores, hair soft natural fine strands, wood its grain, stone mineral grains, metal brushing and tiny scratches. These are examples only: describe the materials on your list and no others. {rule}
Every thing you name must be clearly visible in image 2. Never add objects, people or text. Do not mention freckles, moles, scars, droplets, spray, dust, particles, petals, sparkles, stray hairs or other small marks and loose things unless they are clearly visible in image 2. Do not describe composition, framing or camera.
Reply with one JSON object only: {{"materials": ["each material in image 2"], "prompt": "40 to 80 words"}}"""

VERIFY_PROMPT = """Image 1 is a region of a picture. Image 2 is the same region after a generative upscale that should only add fine detail and sharpness.
They are the same if the same objects, people, faces, text, shapes and colours are in the same places. New fine texture and sharper detail are expected and count as the same.
Reply with one JSON object only: {"same": true or false, "problem": "what changed, empty if same", "fix": "a short description of what this region must show, empty if same"}"""

VERIFY_REDRAW_PROMPT = """Image 1 is a picture. Image 2 is the same picture after a creative redraw that may add new texture and richer detail, and may change the rendering style and colours.
They are the same if the same objects, people, faces and text are in the same places, with the same poses and expressions. New detail, texture, finish, style and colours count as the same.
Reply with one JSON object only: {"same": true or false, "problem": "what changed, empty if same", "fix": "a short description of what this region must show, empty if same"}"""


def ask_vlm(clip, prompt, images, max_length, seed, node_id):
    tokens = clip.tokenize(prompt, images=images, min_length=1, thinking=False)
    text = _generate_text(clip, tokens, node_id, do_sample=True, max_length=max_length, temperature=0.4,
                          top_k=40, top_p=0.9, min_p=0.05, repetition_penalty=1.05, presence_penalty=0.0, seed=seed, mtp=True)
    return text.partition("</think>")[2].strip() or text.strip()


def lanczos(image, width, height):
    return comfy.utils.common_upscale(image.movedim(-1, 1), width, height, "lanczos", "disabled").movedim(1, -1).float().cpu().clamp(0, 1)


def sample(model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent, denoise=1.0):
    """KSampler without the live preview. The frontend shows a node's last preview instead of its outputs, so Compare
    Images fed with both outputs of this node showed that small preview on both sides of the slider."""
    pbar = comfy.utils.ProgressBar(steps)
    noise = comfy.sample.prepare_noise(latent["samples"], seed)
    return comfy.sample.sample(model, noise, steps, cfg, sampler_name, scheduler, positive, negative, latent["samples"], denoise=denoise,
                               noise_mask=latent.get("noise_mask"), callback=lambda step, x0, x, total: pbar.update_absolute(step + 1, total),
                               disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED, seed=seed)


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
    samples = sample(model, seed, render["steps"], render["cfg"], render["sampler_name"], render["scheduler"], positive, negative, latent)
    (decoded,) = VAEDecode().decode(vae, {"samples": samples})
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
        samples = sample(model, seed, 1, 1.0, "euler", "simple", positive, negative, latent)
        (decoded,) = VAEDecode().decode(vae, {"samples": samples})
        out = SeedVR2PostProcessing.execute(decoded, crop, "lab").result[0].float().cpu()
        _, weight = seam_masks(done[y0:y1, x0:x1], box, w, h, max(1, overlap // 2))
        canvas[:, y0:y1, x0:x1] = crop + weight[None, :, :, None] * (out - crop)
        done[y0:y1, x0:x1] = True
        pbar.update(1)
    return canvas


def describe_style(vlm, style_image, max_length, seed, node_id):
    """Medium and finish of the style image. Its colours reach the result through the colour transfer, not the prompt."""
    reply = ask_vlm(vlm, STYLE_PROMPT, [fit(style_image[:1, ..., :3], 768)], max_length, seed, node_id)
    data = parse_reply(reply)
    return ", ".join(p for p in (as_text(data.get("medium")), as_text(data.get("style"))) if p) or reply[:200].strip()


def redraw_prompt(vlm, image, style_image, style_ref, seed, node_id):
    if style_image is None:
        prompt, images = CREATIVE_PROMPT, [fit(image[:1], 768)]
    else:
        prompt, images = RESTYLE_PROMPT.format(style=style_ref), [fit(image[:1], 768), fit(style_image[:1, ..., :3].float().cpu(), 768)]
    reply = ask_vlm(vlm, prompt, images, 300, seed, node_id)
    return str(parse_reply(reply).get("prompt") or "").strip() or style_ref or reply.strip()


def redraw(model, patch, clip, vae, image, prompt, strength, control, render):
    """Redraw the whole picture once at about one megapixel, before any upscaling, and return it at that size.

    One pass sees the whole picture, so what it invents is coherent, and it costs one tile where redrawing the
    enlarged canvas costs one per tile. A tile also sees too little to change the medium: held to a photograph
    it turns linework into hatching. Freer than denoise 0.7 a style turned into posterised blotches, and with the
    ControlNet at 0.6 a plain backdrop came out as a camouflage pattern.
    """
    h, w = image.shape[1:3]
    k = (1024 * 1024 / (w * h)) ** 0.5
    w, h = round(w * k), round(h * k)
    pixels = F.pad(lanczos(image, w, h).movedim(-1, 1), (0, -w % 16, 0, -h % 16), mode="replicate").movedim(1, -1)
    (latent,) = VAEEncode().encode(vae, pixels)
    (model,) = ZImageFunControlnet().diffsynth_controlnet(model, patch, vae, image=pixels, strength=control)
    samples = sample(model, render["seed"], render["steps"], render["cfg"], render["sampler_name"], render["scheduler"],
                     encode(clip, prompt), encode(clip, NEGATIVE), latent, denoise=0.35 + 0.35 * strength)
    (decoded,) = VAEDecode().decode(vae, {"samples": samples})
    return decoded[:, :h, :w, :3].float().cpu()


def analyze(vlm, image, notes, scene_width_m, style_ref, style_strength, max_length, seed, node_id):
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
        "style_ref": style_ref,
        "style_strength": style_strength,
    }


def plan_tiles(vlm, image, original, analysis, tile_size, overlap, creativity, max_length, seed, node_id):
    h, w = image.shape[1:3]
    magnification = w / original.shape[2]
    boxes = tile_grid(w, h, tile_size, overlap)
    thumb = fit(image[:1].float().cpu(), 640)
    thumb_scale = thumb.shape[2] / w
    tiles = []
    lines = [f"{len(boxes)} tiles, magnification {magnification:.2f}x, creativity {creativity:g}"]
    style = analysis["style_ref"]
    in_style = bool(style) and analysis["style_strength"] >= 0.5
    level = min(int(creativity * len(CREATIVITY_RULES)), len(CREATIVITY_RULES) - 1)
    rule = STYLED_RULE if in_style and level == 0 else CREATIVITY_RULES[level]
    if in_style:
        look, surface, suffix = f"in this style: {style}", "say how that style renders it this close", f" {style}. Intricate detail, high resolution."
    else:
        look = "as if the real thing were photographed in macro" + (f", with a touch of this style: {style}" if style else "")
        surface, suffix = "say what it is really made of and what its real surface looks like this close", " Photorealistic macro photograph, true-to-life material texture, natural detail, 8k." + (f" A touch of {style}." if style else "")
    pbar = comfy.utils.ProgressBar(len(boxes))
    for i, box in enumerate(boxes):
        comfy.model_management.throw_exception_if_processing_interrupted()
        x0, y0, x1, y1 = box
        prompt = TILE_PROMPT.format(summary=analysis["summary"], lighting=analysis["lighting"] or "as in the picture",
                                    palette=analysis["palette"] or "as in the picture", span=physical_span((x1 - x0) / w * analysis["scene_width_m"]),
                                    magnification=magnification, look=look, surface=surface, rule=rule)
        images = [outline_box(thumb, box, thumb_scale), fit(image[:1, y0:y1, x0:x1, :3].float().cpu(), 512)]
        reply = ask_vlm(vlm, prompt, images, max_length, seed + i, node_id)
        data = parse_reply(reply)
        detail = str(data.get("prompt") or "").strip() or f"{analysis['materials']}, fine natural detail"
        tiles.append({"box": box, "prompt": detail + suffix})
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


def verify_repair(model, patch, clip, vae, source, base, image, tiles, max_rounds, difference_threshold, vlm, max_length, node_id):
    """Shrink every tile of `image` back to `source`, the level it was enlarged from, and redraw the ones that no longer agree with it.

    `base` is the canvas the tiles were rendered on; a repaired tile is drawn on it again.
    """
    check_canvas(image, tiles)
    render = tiles["render"]
    w, h = tiles["canvas"]
    image = image.float().cpu().clone()
    source = source[..., :3].float().cpu()
    base = base[..., :3].float().cpu()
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


def slider(name, default, tooltip):
    return io.Float.Input(name, default=default, min=0.0, max=1.0, step=0.05, display_mode=io.NumberDisplay.slider, tooltip=tooltip)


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
                io.Image.Input("style_image", optional=True, tooltip=STYLE_TOOLTIP + " Here only its description is used: match the colours with Transfer Color and redraw the picture in the style before this node, or use Generative Upscale, which does both."),
                slider("style_strength", 0.5, STYLE_STRENGTH_TOOLTIP),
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
    def execute(cls, vlm, image, notes, scene_width_m, style_strength, max_length, seed, style_image=None) -> io.NodeOutput:
        style_ref = describe_style(vlm, style_image, max_length, seed, cls.hidden.unique_id) if style_image is not None and style_strength > 0 else ""
        analysis = analyze(vlm, image, notes, scene_width_m, style_ref, style_strength, max_length, seed, cls.hidden.unique_id)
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
                slider("creativity", 0.0, "0 = describe only the detail a sharp photograph of this content would show; higher values ask for richer, more inventive detail."),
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
        w, h = tiles["canvas"]
        return io.NodeOutput(*verify_repair(model, model_patch, clip, vae, source, lanczos(source[..., :3], w, h), image, tiles, max_rounds, difference_threshold, vlm, max_length, cls.hidden.unique_id))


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
            description="Makes the image `scale` times larger in one node. The first level, up to 4x, is restored with SeedVR2. Every level after it doubles the size at most and is redrawn tile by tile by Z-Image, each tile with its own prompt, held to the level above and checked against it. With creativity above 0 or a style image, Z-Image first redraws the whole picture once at about one megapixel and the levels start from that.",
            inputs=[
                io.Image.Input("image", tooltip="The original image."),
                io.Float.Input("scale", default=4.0, min=1.0, max=128.0, step=0.5, display_name="scale (x times larger)", tooltip="Final size = original size x scale, for example 4 turns 1024 px into 4096 px. The levels are planned automatically."),
                io.Model.Input("restore_model", tooltip="SeedVR2 model. It sharpens the first level (up to 4x) and keeps shapes, faces and colours as they are."),
                io.Vae.Input("restore_vae", tooltip="SeedVR2 VAE."),
                io.Clip.Input("vlm", optional=True, tooltip=VLM_TOOLTIP + " Writes the prompts and checks the result. vlm, model, model_patch, clip and vae are only needed past 4x, for creativity and for a style image; without them the image is only resized past 4x."),
                io.Model.Input("model", optional=True, tooltip="Z-Image base. It draws the creative redraw and the new detail of every level past 4x."),
                ModelPatch.Input("model_patch", optional=True, tooltip=PATCH_TOOLTIP),
                io.Clip.Input("clip", optional=True, tooltip="Text encoder of the model."),
                io.Vae.Input("vae", optional=True, tooltip="VAE of the model."),
                slider("creativity", 0.0, CREATIVITY_TOOLTIP),
                io.Image.Input("style_image", optional=True, tooltip=STYLE_TOOLTIP + " Needs the detail models."),
                slider("style_strength", 0.5, STYLE_STRENGTH_TOOLTIP),
                io.String.Input("notes", multiline=True, default="", tooltip="Optional facts for the analysis, for example 'macro photo of granite'."),
                io.Float.Input("scene_width_m", default=0.0, min=0.0, max=1e7, step=0.001, tooltip="Real-world width of the scene in metres. 0 = estimated by the VLM."),
                io.Int.Input("verify_rounds", default=2, min=0, max=8, tooltip="Repair rounds per level past 4x. 0 only checks and reports there, and skips the check of the creative redraw."),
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
    def execute(cls, image, scale, restore_model, restore_vae, creativity, style_strength, notes, scene_width_m, verify_rounds, seed, tile_size, overlap, steps, cfg,
                sampler_name, scheduler, control, lock_radius, difference_threshold, style_image=None, vlm=None, model=None, model_patch=None, clip=None, vae=None) -> io.NodeOutput:
        node_id = cls.hidden.unique_id
        original = image[..., :3].float().cpu()
        h, w = original.shape[1:3]
        target = (round(w * scale), round(h * scale))
        lines = []
        connected = [x is not None for x in (vlm, model, model_patch, clip, vae)]
        if style_image is not None and style_strength <= 0:
            lines.append("style image ignored: style_strength is 0")
            style_image = None
        strength = max(creativity, style_strength if style_image is not None else 0.0)
        redraw_control = 1 - 0.2 * style_strength if style_image is not None else 1.0  # a new medium needs some room
        if strength > 0 and not all(connected):
            lines.append("creativity and style skipped: they need vlm, model, model_patch, clip and vae. Use GAP-Generative-Upscale-Creative.json.")
            strength, style_image = 0.0, None
        if strength > 0:
            k = (1024 * 1024 / (w * h)) ** 0.5
            w, h = round(w * k), round(h * k)
        sizes = pass_sizes(w, h, target[0] / w)[:-1] + [target]
        lines.insert(0, f"{original.shape[2]}x{original.shape[1]} -> {target[0]}x{target[1]} ({scale:g}x) in {len(sizes)} level(s): " + ", ".join(f"{a}x{b}" for a, b in sizes))
        generate = len(sizes) > 1 and any(connected)
        if generate and not all(connected):
            raise ValueError("Levels past 4x need vlm, model, model_patch, clip and vae. Connect all five, or none of them to only resize past 4x.")
        sampling = {"seed": seed, "steps": steps, "cfg": cfg, "sampler_name": sampler_name, "scheduler": scheduler}
        # one pass per model: everything the VLM writes comes first, then the redraw, then the restore
        style_ref = ""
        if strength > 0:
            if style_image is not None:
                style_ref = describe_style(vlm, style_image, 512, seed, node_id)
                # at full strength skin took the dominant colour of the style image
                original = ColorTransfer.execute(original, style_image, "mkl_lab", {"source_stats": "per_frame"}, 0.6 * style_strength).result[0][..., :3].float().cpu()
            prompt = redraw_prompt(vlm, original, style_image, style_ref, seed, node_id)
        if generate:
            analysis = analyze(vlm, original, notes, scene_width_m, style_ref, style_strength, 512, seed, node_id)
            lines.append("analysis: " + json.dumps(analysis))
        if strength > 0:
            source = original
            original = redraw(model, model_patch, clip, vae, source, prompt, strength, redraw_control, sampling)
            lines.append(f"redrawn at {w}x{h}, strength {strength:g}: {prompt}")
            if verify_rounds > 0:
                shown = fit(original, 768)
                data = parse_reply(ask_vlm(vlm, VERIFY_REDRAW_PROMPT, [resize(source[:1], shown.shape[2], shown.shape[1]), shown], 160, seed, node_id))
                if data and not as_bool(data.get("same", True)):
                    fix = str(data.get("fix") or "").strip()
                    lines.append(f"  changed: {data.get('problem') or 'changed'}; redrawn once more at strength {strength / 2:g}")
                    original = redraw(model, model_patch, clip, vae, source, f"{fix}. {prompt}" if fix else prompt, strength / 2, redraw_control, {**sampling, "seed": seed + 7919})
        current = original
        for k, (pw, ph) in enumerate(sizes):
            source = current
            current = lanczos(source, pw, ph)
            if k == 0:  # a second restore of restored pixels stylises them and shows the borders of its attention windows
                if strength > 0:  # with the redraw models still loaded, SeedVR2 took two minutes to start
                    comfy.model_management.unload_all_models()
                current = restore(restore_model, restore_vae, current, tile_size, overlap, seed)
                lines.append(f"--- level 1: {pw}x{ph}, restored")
                continue
            if not generate:
                lines.append(f"--- level {k + 1}: {pw}x{ph}, resized only")
                continue
            tiles, report = plan_tiles(vlm, current, original, analysis, tile_size, overlap, 0.0, 220, seed + 1000 * k, node_id)
            render = {**sampling, "seed": seed + 1000 * k, "control": control, "sigma": lock_radius * pw / source.shape[2]}
            refined, tiles = refine(model, model_patch, clip, vae, current, tiles, render)
            current, verify_report = verify_repair(model, model_patch, clip, vae, source, current, refined, tiles, verify_rounds, difference_threshold, vlm, 160, node_id)
            lines += [f"--- level {k + 1}: {pw}x{ph}, generated", report, verify_report]
        return io.NodeOutput(current, lanczos(image[..., :3], *target), "\n".join(lines))


NODES = [GenerativeUpscale, RestoreTiles, AnalyzeImage, TilePrompts, GenerativeTileRefine, VerifyRepair]
