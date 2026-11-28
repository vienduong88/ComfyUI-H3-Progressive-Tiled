"""Experimental MiniMax H3 progressive-resolution tiled sampler."""

from copy import copy
import logging

import torch

import comfy.model_management
import comfy.patcher_extension
import comfy.samplers
import comfy.utils
from comfy.ldm.minimax.latent_upscaler import MiniMaxH3LatentUpscaler
from comfy_api.latest import ComfyExtension, io
from comfy_extras.nodes_hunyuan import LatentUpscaleModelLoader
import folder_paths

from .engine import GlobalTileCoordinates, load_speed_helpers, run_progressive
from .progress import TerminalProgress
from .resize_av import H3AVLatentScaleToSide, H3CropToTarget
from .preview import SamplerPreview
from .presets import PRESETS, apply_preset, resolve_preset
from .image_ratio import H3ImageCropResizeRatio
from .refine_loras import apply_refine_loras

WEB_DIRECTORY = "./web"


def cloned_tile_guider(guider, canvas_hw):
    tiled_guider = copy(guider)
    tiled_guider.model_patcher = guider.model_patcher.clone()
    coordinates = GlobalTileCoordinates(*canvas_hw)
    tiled_guider.model_patcher.add_wrapper_with_key(
        comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
        "h3_progressive_global_tile_coordinates", coordinates)
    tiled_guider.model_options = tiled_guider.model_patcher.model_options
    return tiled_guider, coordinates


def learned_upscale(model, video, hw):
    size = (video.shape[2], *hw)
    if tuple(video.shape[2:]) == size:
        return video
    comfy.model_management.load_models_gpu([model], memory_required=model.model.memory_required(video.shape, size))
    result = model.model(video.to(device=model.load_device, dtype=model.model_dtype()), size)
    return result.to(device="cpu", dtype=video.dtype)


def build_stage_schedule(guider, stage1_steps, stage2_steps, scheduler, tile_mode, refine_steps, stage3_steps=0):
    if stage1_steps < 1 or stage2_steps < 0:
        raise ValueError("Each full-frame stage needs at least one step.")
    if stage3_steps < 0:
        raise ValueError("Stage 3 steps cannot be negative.")
    if stage3_steps and tile_mode == "speed_continuation_legacy":
        raise ValueError("Optional stage 3 requires model_upscale or anchored_refine.")
    total = stage1_steps + stage2_steps + stage3_steps
    if tile_mode == "speed_continuation_legacy":
        total += refine_steps
    sampling = guider.model_patcher.get_model_object("model_sampling")
    if scheduler == "beta57":
        return comfy.samplers.beta_scheduler(sampling, total, alpha=0.5, beta=0.7).detach().cpu()
    return comfy.samplers.calculate_sigmas(sampling, scheduler, total).detach().cpu()


def scheduler_sigmas(guider, name, steps):
    sampling = guider.model_patcher.get_model_object("model_sampling")
    if name == "beta57":
        return comfy.samplers.beta_scheduler(sampling, steps, alpha=0.5, beta=0.7).detach().cpu().float()
    return comfy.samplers.calculate_sigmas(sampling, name, steps).detach().cpu().float()


def reshape_schedule(guider, values, name):
    if name == "inherit":
        return values.clone()
    curve = scheduler_sigmas(guider, name, len(values)-1)
    if len(curve) != len(values) or not torch.isfinite(curve).all() or float(curve[0]-curve[-1]) <= 0:
        raise ValueError(f"Scheduler {name} did not produce the requested number of finite steps.")
    curve = (curve-curve[-1]) / (curve[0]-curve[-1])
    result = values[-1] + curve * (values[0]-values[-1])
    result[0], result[-1] = values[0], values[-1]
    return result


class H3ProgressiveTiledSampler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        loras = folder_paths.get_filename_list("loras") or ["(no LoRA installed)"]
        return io.Schema(
            node_id="H3ProgressiveTiledSampler",
            display_name="H3 Progressive Tiled Sampler (Experimental)",
            category="sampling/minimax",
            is_experimental=True,
            description=("Experimental v0.25: optional LMS Sharp and IC LoRA only during Refine, with independent weights. Independent temporal segments for Stage 1, Stage 2 and Refine (default OFF, 5 seconds, 24 decoded context frames), synchronized AV slices and cosine overlap transitions. Linked shot-seconds widget/socket, saved and automatic presets, separate stage samplers/schedulers and bounded TAEH3 previews. T2V and native H3 Ref2V conditioning through the guider. Complete the video, then use the native H3 learned "
                         "latent upscaler. Tile refinement remains experimental and is off in model_upscale mode. "
                         "Adaptive overlapping spatial tiles can be smaller than stage 2. Requires an empty H3 AV latent and SPEED. No masks or I2V keyframes yet."),
            inputs=[
                io.Noise.Input("noise"), io.Guider.Input("guider"),
                io.Sigmas.Input("sigmas"), io.Latent.Input("latent_image"),
                io.Int.Input("stage1_width", default=864, min=32, max=8192, step=16),
                io.Int.Input("stage1_height", default=480, min=32, max=8192, step=16),
                io.Int.Input("stage2_width", default=1920, min=32, max=8192, step=16),
                io.Int.Input("stage2_height", default=1080, min=32, max=8192, step=8),
                io.Int.Input("target_width", default=3840, min=32, max=8192, step=16),
                io.Int.Input("target_height", default=2160, min=32, max=8192, step=8),
                io.Int.Input("tile_width", default=2048, min=32, max=8192, step=32),
                io.Int.Input("tile_height", default=1152, min=32, max=8192, step=8),
                io.Int.Input("stage1_end", default=1, min=1, max=1000,
                             tooltip="Number of sigma steps completed before the first upscale."),
                io.Int.Input("stage2_end", default=2, min=2, max=1000,
                             tooltip="Legacy mode only: total steps completed before switching to tiles."),
                io.Combo.Input("tile_mode", options=["model_upscale", "anchored_refine", "speed_continuation_legacy"],
                               default="model_upscale", optional=True),
                io.Float.Input("tile_denoise", default=0.05, min=0.01, max=0.8, step=0.01, optional=True),
                io.Int.Input("tile_refine_steps", default=3, min=1, max=20, optional=True),
                io.Float.Input("structure_lock", default=0.0, min=0.0, max=1.0, step=0.05, optional=True,
                               tooltip="Preserve the completed video's low-frequency color, layout and motion. 1 = strongest lock."),
                io.Boolean.Input("global_context", default=False, optional=True,
                                 tooltip="Give each tile a shared full-frame video reference through H3 reference tokens. Uses additional memory."),
                io.LatentUpscaleModel.Input("latent_upscale_model", optional=True,
                                           tooltip="Load the MiniMax H3 latent upscaler, not an LTX upscaler."),
                io.Float.Input("tile_overlap", default=0.10, min=0.05, max=0.75, step=0.025, optional=True,
                               tooltip="Minimum spatial overlap fraction. Tile grid grows automatically; tile sizes may be smaller than stage 2. Only used by tile modes."),
                io.Combo.Input("tile_coordinates", options=["global", "native_local"], default="global", optional=True,
                               tooltip="global keeps canvas RoPE coordinates. native_local uses unmodified H3 coordinates per tile for comparison if high-resolution refinement breaks."),
                io.Combo.Input("upscale_model_name", options=folder_paths.get_filename_list("latent_upscale_models"),
                               default="minimax_h3_latent_upscaler_3d_bf16.safetensors", optional=True,
                               tooltip="Load the H3 latent upscaler inside this node. An external connected model takes precedence."),
                io.Combo.Input("step_mode", options=["input_sigmas", "per_stage"], default="input_sigmas", optional=True,
                               tooltip="per_stage builds native sigmas from stage1_steps + stage2_steps. It ignores the connected SIGMAS and old stage end widgets."),
                io.Int.Input("stage1_steps", default=1, min=1, max=1000, optional=True),
                io.Int.Input("stage2_steps", default=1, min=1, max=1000, optional=True),
                io.Combo.Input("stage_scheduler", options=list(dict.fromkeys([*comfy.samplers.KSampler.SCHEDULERS, "beta57"])), default="simple", optional=True),
                io.Boolean.Input("enable_stage3", default=False, optional=True,
                                 tooltip="Add a full-frame generation stage before final upscale/refine. Costs full-frame memory at its resolution."),
                io.Int.Input("stage3_width", default=2560, min=32, max=8192, step=32, optional=True),
                io.Int.Input("stage3_height", default=1440, min=32, max=8192, step=32, optional=True),
                io.Int.Input("stage3_steps", default=1, min=1, max=1000, optional=True),
                io.Int.Input("global_reference_width", default=960, min=32, max=8192, step=32, optional=True,
                             tooltip="Maximum width for the shared stage-2 video reference; preserves approximate aspect and patch alignment. Only used with global_context."),
                io.Int.Input("global_reference_height", default=544, min=32, max=8192, step=32, optional=True,
                             tooltip="Maximum height for the shared stage-2 video reference. Independent of tile_coordinates and stage 1 size."),
                io.Boolean.Input("preview_enabled", default=True, optional=True,
                                 tooltip="Use the ComfyUI latent preview method. Tile previews are stitched into a full canvas once per refine step."),
                io.Combo.Input("preset", options=["Custom", *PRESETS], default="Custom", optional=True,
                               tooltip="Apply the supplied Full HD or 4K configuration. Editing a preset field switches to Custom in the UI."),
                io.Combo.Input("preview_mode",options=["ComfyUI","TAEH3 Fast","TAEH3 Clear"],default="TAEH3 Fast",optional=True),
                io.Int.Input("preview_max_size",default=512,min=128,max=1024,step=64,optional=True),
                io.Int.Input("preview_every",default=1,min=1,max=20,optional=True,
                             tooltip="Decode every N preview events; resolution transitions and final result always update."),
                io.Combo.Input("preview_frame",options=["first","middle","last","cycle"],default="middle",optional=True),
                io.Combo.Input("preview_device",options=["auto","cpu"],default="auto",optional=True),
                *[io.Combo.Input(f"stage{i}_sampler", options=[name for name in comfy.samplers.KSampler.SAMPLERS if name not in ("dpm_fast", "dpm_adaptive")],
                                 default="euler", optional=True) for i in (1, 2, 3)],
                *[io.Combo.Input(f"stage{i}_scheduler", options=["inherit", *dict.fromkeys([*comfy.samplers.KSampler.SCHEDULERS, "beta57"])],
                                 default="inherit", optional=True,
                                 tooltip="Reshape this stage inside its existing sigma endpoints. inherit preserves the shared schedule; one step has no interior sigma to change.") for i in (1, 2, 3)],
                io.Combo.Input("refine_sampler", options=["euler", "heun", "dpm_2"], default="euler", optional=True,
                               tooltip="Tile rounds restart each sampler call. Only samplers without multistep history are offered."),
                io.Combo.Input("refine_scheduler", options=["linear", *dict.fromkeys([*comfy.samplers.KSampler.SCHEDULERS, "beta57"])],
                               default="linear", optional=True),
                io.Boolean.Input("auto_preset_enabled", default=True, optional=True),
                io.Float.Input("auto_preset_seconds", default=5.0, min=0.0, max=3600.0, step=0.1, optional=True),
                io.String.Input("auto_preset_before", default="Saved: 1080p Superfast", optional=True),
                io.String.Input("auto_preset_after", default="Saved: 1080p Superfast + Tile", optional=True),
                io.Float.Input("auto_shot_seconds", default=5.0, min=0.0, max=3600.0, step=0.1, optional=True,
                               tooltip="Requested shot duration in seconds; may be connected. 0 reads actual H3 latent duration, including frame alignment."),
                io.String.Input("auto_preset_data", default="{}", optional=True),
                *[field for stage in ("stage1", "stage2", "refine") for field in (
                    io.Boolean.Input(f"{stage}_segmented", default=False, optional=True,
                                     tooltip="Process this stage in overlapping temporal segments. OFF processes the entire shot as before."),
                    io.Float.Input(f"{stage}_segment_seconds", default=5.0, min=0.1, max=3600.0, step=0.1, optional=True,
                                   tooltip="Segment length including context. Rounded up to whole H3 video tokens; does not change shot duration."),
                    io.Int.Input(f"{stage}_context_frames", default=24, min=0, max=86400, optional=True,
                                 tooltip="Overlap in decoded frames at 24 fps, rounded outward to whole H3 tokens. Capped to keep segments advancing."),
                )],
                io.Boolean.Input("refine_sharp_enabled", default=False, optional=True,
                                 tooltip="Apply original LMS Sharp only during Refine. Stage 1/2 keep the input model. Ignored in model_upscale mode."),
                io.Combo.Input("refine_sharp_lora", options=loras, optional=True,
                               default=next((n for n in loras if n.endswith("minimax_h3_lms_v1.0_r64.safetensors")), loras[0])),
                io.Float.Input("refine_sharp_strength", default=1.0, min=0.0, max=2.0, step=0.05, optional=True),
                io.Boolean.Input("refine_ic_enabled", default=False, optional=True,
                                 tooltip="Apply original IC LoRA after LMS Sharp, only during Refine. Keeps your refine schedule and conditioning; this is not the standalone IC recipe."),
                io.Combo.Input("refine_ic_lora", options=loras, optional=True,
                               default=next((n for n in loras if n.endswith("open_h3_regenerate_2k_ic_lora.safetensors")), loras[0])),
                io.Float.Input("refine_ic_strength", default=1.0, min=0.0, max=2.0, step=0.05, optional=True),
                io.Boolean.Input("enable_stage2", default=True, optional=True,
                                 tooltip="OFF skips Stage 2. If Stage 3 is also OFF, Stage 1 completes the entire schedule."),
                io.Boolean.Input("stage2_tiled", default=False, optional=True),
                io.Int.Input("stage2_tile_width", default=1024, min=32, max=8192, step=32, optional=True),
                io.Int.Input("stage2_tile_height", default=576, min=32, max=8192, step=32, optional=True),
                io.Boolean.Input("enable_refine", default=True, optional=True,
                                 tooltip="Stage 3: final upscale/refine. OFF returns the last enabled generation stage."),
                io.Boolean.Input("refine_tiled", default=True, optional=True,
                                 tooltip="OFF runs refinement on the whole frame. model_upscale does not denoise."),
            ],
            outputs=[io.Latent.Output(display_name="latent"), io.String.Output(display_name="report"),
                     io.Latent.Output(display_name="base_latent"), io.Latent.Output(display_name="upscaled_latent")],
        )

    @classmethod
    def execute(cls, noise, guider, sigmas, latent_image, latent_upscale_model=None,
                upscale_model_name="minimax_h3_latent_upscaler_3d_bf16.safetensors", **settings):
        terminal = TerminalProgress()
        try:
            return cls._run(noise, guider, sigmas, latent_image, latent_upscale_model,
                            upscale_model_name, terminal, settings)
        finally:
            terminal.close()

    @classmethod
    def _run(cls, noise, guider, sigmas, latent_image, latent_upscale_model, upscale_model_name, terminal, settings):
        settings, upscale_model_name, preset_report = resolve_preset(settings, latent_image, upscale_model_name)
        logging.info("[H3 Progressive Tiled] %s", preset_report)
        refine_loras = {f"{name}_{field}": settings.pop(f"refine_{name}_{field}", default)
                        for name in ("sharp", "ic")
                        for field, default in (("enabled", False), ("lora", ""), ("strength", 1.0))}
        active_loras = [f"{name}={refine_loras[name+'_lora']} @ {refine_loras[name+'_strength']:g}"
                       for name in ("sharp", "ic") if refine_loras[name+"_enabled"] and refine_loras[name+"_strength"] != 0]
        def refine_guider_factory(source):
            with terminal.phase("Load Refine LMS Sharp / IC LoRA"):
                return apply_refine_loras(source, **refine_loras)
        for name in ("enable_stage3", "stage3_width", "stage3_height", "stage3_steps", "stage3_sampler", "stage3_scheduler"):
            settings.pop(name, None)
        preview_enabled = settings.pop("preview_enabled", True)
        preview = SamplerPreview(guider.model_patcher,
                                 mode=settings.pop("preview_mode", "TAEH3 Fast"),
                                 max_size=settings.pop("preview_max_size",512),
                                 interval=settings.pop("preview_every",1),
                                 frame=settings.pop("preview_frame","middle"),
                                 device=settings.pop("preview_device","auto"))
        step_mode = settings.pop("step_mode", "input_sigmas")
        enable_stage2 = settings.get("enable_stage2", True)
        enable_refine = settings.get("enable_refine", True)
        if not enable_refine:
            settings["tile_mode"] = "model_upscale"
        stage1_steps = settings.pop("stage1_steps", 1)
        stage2_steps = settings.pop("stage2_steps", 1)
        scheduler = settings.pop("stage_scheduler", "simple")
        if step_mode == "per_stage":
            sigmas = build_stage_schedule(guider, stage1_steps, stage2_steps if enable_stage2 else 0, scheduler,
                                          settings.get("tile_mode", "model_upscale"),
                                          settings.get("tile_refine_steps", 3),
                                          0)
            settings["stage1_end"] = stage1_steps
            settings["stage2_end"] = stage1_steps + (stage2_steps if enable_stage2 else 0)
        elif step_mode != "input_sigmas":
            raise ValueError("Unknown step mode.")
        stage_names = [settings.pop(f"stage{i}_sampler", "euler") for i in (1, 2)]
        stage_samplers = [comfy.samplers.sampler_object(name) for name in stage_names]
        if enable_stage2 and settings.get("stage2_tiled", False) and stage_names[1] not in ("euler", "heun", "dpm_2"):
            raise ValueError("Stage 2 tiles support euler, heun and dpm_2 (no multistep history).")
        stage_schedulers = [settings.pop(f"stage{i}_scheduler", "inherit") for i in (1, 2)]
        refine_name = settings.pop("refine_sampler", "euler")
        if refine_name not in ("euler", "heun", "dpm_2"):
            raise ValueError("Tile refinement supports euler, heun and dpm_2 (no multistep history).")
        refine_sampler = comfy.samplers.sampler_object(refine_name)
        refine_scheduler = settings.pop("refine_scheduler", "linear")
        sigmas = sigmas.detach().cpu().float().clone()
        full_end = len(sigmas)-1 if settings.get("tile_mode", "model_upscale") != "speed_continuation_legacy" else settings.get("stage2_end", 2)
        boundaries = [0] + ([settings.get("stage1_end", 1)] if enable_stage2 else [])
        boundaries += [full_end]
        if any(b <= a for a, b in zip(boundaries, boundaries[1:])):
            raise ValueError("Each enabled stage needs at least one step.")
        for i, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
            sigmas[start:end+1] = reshape_schedule(guider, sigmas[start:end+1], stage_schedulers[i])
        refine_sigmas = None
        if settings.get("tile_mode") == "anchored_refine":
            refine_sigmas = torch.linspace(float(settings.get("tile_denoise", .05)), 0., settings.get("tile_refine_steps", 3)+1)
            if refine_scheduler != "linear":
                refine_sigmas = reshape_schedule(guider, refine_sigmas, refine_scheduler)
        elif settings.get("tile_mode") == "speed_continuation_legacy" and refine_scheduler != "linear":
            sigmas[full_end:] = reshape_schedule(guider, sigmas[full_end:], refine_scheduler)
        if enable_refine and latent_upscale_model is None and settings.get("tile_mode", "model_upscale") != "speed_continuation_legacy":
            with terminal.phase("Load latent upscale model"):
                latent_upscale_model = LatentUpscaleModelLoader.execute(upscale_model_name).result[0]
        if latent_upscale_model is not None and not isinstance(latent_upscale_model.model, MiniMaxH3LatentUpscaler):
            raise ValueError("Use minimax_h3_latent_upscaler_3d_bf16.safetensors, not an LTX/Hunyuan upscaler.")
        helpers = load_speed_helpers(folder_paths.get_folder_paths("custom_nodes"))
        pbar = comfy.utils.ProgressBar(1)
        stages = {}
        def upscaler(video, hw):
            with terminal.phase(f"H3 latent upscale {hw[1]*16}x{hw[0]*16}"):
                return learned_upscale(latent_upscale_model, video, hw)
        output, report = run_progressive(
            noise, guider, sigmas, latent_image, helpers=helpers,
            sampler=stage_samplers[0], stage_samplers=stage_samplers,
            refine_sampler=refine_sampler, refine_sigmas=refine_sigmas,
            refine_guider_factory=refine_guider_factory if active_loras else None,
            progress=lambda done, total: pbar.update_absolute(done, total),
            interrupt=comfy.model_management.throw_exception_if_processing_interrupted,
            coordinates_factory=cloned_tile_guider, upscale_video=None if latent_upscale_model is None else upscaler,
            stage_outputs=stages, work_progress=terminal.update,
            on_preview=preview if preview_enabled else None, **settings)
        report += " " + preset_report
        report += (" Refine LoRA: skipped (Stage 3 OFF or model_upscale)." if active_loras and settings.get("tile_mode", "model_upscale") == "model_upscale"
                   else " Refine LoRA only: " + ("; ".join(active_loras) if active_loras else "OFF") + ".")
        report += f" Stage samplers: {stage_names}; stage schedulers: {stage_schedulers}; refine sampler={refine_name}, scheduler={refine_scheduler}."
        return io.NodeOutput(output, report, stages.get("base_latent"), stages.get("upscaled_latent"))


class H3ProgressiveTiledExtension(ComfyExtension):
    async def get_node_list(self):
        return [H3ProgressiveTiledSampler, H3AVLatentScaleToSide, H3CropToTarget, H3ImageCropResizeRatio]


async def comfy_entrypoint():
    return H3ProgressiveTiledExtension()


