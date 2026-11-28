"""Experimental three-stage H3 sampling, with synchronous spatial tile steps."""

from copy import copy
from dataclasses import dataclass
import importlib.util
import logging
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from .temporal import (TemporalAssembly, clear_window_coordinates, plan_windows,
                       set_window_coordinates, slice_av)

log = logging.getLogger(__name__)


def load_speed_helpers(custom_node_roots):
    """Reuse the installed SPEED math without importing its node registration."""
    files = {"spectral": "spectral.py", "flow": "flow.py", "av": "families/h3_video.py"}
    for root in custom_node_roots:
        scripts = Path(root) / "ComfyUI-MiniMax-H3-SPEED" / "speed_scripts"
        if all((scripts / filename).is_file() for filename in files.values()):
            modules = {}
            for name, filename in files.items():
                spec = importlib.util.spec_from_file_location(
                    "_h3_progressive_" + name, scripts / filename)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                modules[name] = module
            return modules
    raise RuntimeError("H3 Progressive Tiled requires the installed ComfyUI-MiniMax-H3-SPEED pack.")


@dataclass(frozen=True)
class Tile:
    y: int
    x: int
    h: int
    w: int

    @property
    def slices(self):
        return (slice(self.y, self.y + self.h), slice(self.x, self.x + self.w))


def patch_grid(pixel_height, pixel_width):
    return (math.ceil(pixel_height / 32) * 2, math.ceil(pixel_width / 32) * 2)


def make_tile_weights(height, width, tile_h, tile_w, overlap=0.10):
    """Normalized cosine feathers form a partition of unity, including borders."""
    tile_h, tile_w = min(tile_h, height), min(tile_w, width)
    if any(v <= 0 or v % 2 for v in (height, width, tile_h, tile_w)):
        raise ValueError("H3 canvas and tile dimensions must be positive even latent sizes.")
    if not 0 < overlap < 1:
        raise ValueError("Tile overlap must be between zero and one.")

    def starts(full, size):
        if size == full:
            return [0]
        minimum_overlap = min(size - 2, math.ceil(size * overlap / 2) * 2)
        stride = size - minimum_overlap
        count = math.ceil((full - size) / stride) + 1
        return sorted({round(i * (full - size) / (count - 1) / 2) * 2 for i in range(count)})

    ys, xs = starts(height, tile_h), starts(width, tile_w)

    def feather(size, positions, index):
        weights = torch.ones(size, dtype=torch.float32)
        def ramp(length):
            return torch.sin((torch.arange(length) + 0.5) * (math.pi / (2 * length))).square()
        if index > 0:
            left = positions[index - 1] + size - positions[index]
            if left > 0:
                weights[:left] *= ramp(left)
        if index + 1 < len(positions):
            right = positions[index] + size - positions[index + 1]
            if right > 0:
                weights[-right:] *= ramp(right).flip(0)
        return weights

    tiles, raw_weights = [], []
    coverage = torch.zeros(height, width, dtype=torch.float32)
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            tile = Tile(y, x, tile_h, tile_w)
            weight = (feather(tile_h, ys, iy)[:, None]
                      * feather(tile_w, xs, ix)[None, :])
            coverage[tile.slices] += weight
            tiles.append(tile)
            raw_weights.append(weight)
    assert bool((coverage > 0).all())
    return [(tile, weight / coverage[tile.slices]) for tile, weight in zip(tiles, raw_weights)]


def global_spatial_grid(height, width, tile):
    """H3 area-normalized patch coordinates, cropped from the full canvas grid."""
    area = math.sqrt(height * width)
    hh = ((torch.arange(tile.h // 2, dtype=torch.float64) * 2 + tile.y
           + (area - height) / 2) * 32 / area)
    ww = ((torch.arange(tile.w // 2, dtype=torch.float64) * 2 + tile.x
           + (area - width) / 2) * 32 / area)
    h, w = torch.meshgrid(hh, ww, indexing="ij")
    return torch.stack((h.flatten(), w.flatten()), dim=-1)


class GlobalTileCoordinates:
    """Execution-scoped diffusion wrapper; all changes live on a cloned patcher."""

    def __init__(self, height, width):
        self.height, self.width = height, width
        self.tile = None
        self.mode = "global"
        self.video_times = None
        self.audio_start = 0

    def __call__(self, executor, x, timestep, context, transformer_options, **kwargs):
        spatial = self.tile is not None and self.mode == "global"
        if not spatial and self.video_times is None:
            return executor(x, timestep, context, transformer_options, **kwargs)
        payload = kwargs.get("minimax_payload")
        if not payload or payload.get("layout") is None:
            raise RuntimeError("H3 tile coordinates require this ComfyUI's prebuilt minimax layout.")
        payload = payload.copy()
        layout = copy(payload["layout"])
        layout.position_ids = layout.position_ids.clone()
        tile = self.tile
        grid = global_spatial_grid(self.height, self.width, tile) if spatial else None
        frames = x[0].shape[2]
        area = math.sqrt(self.height * self.width)
        low = (1 - self.width / area) * 16
        high = low + (self.width - 2) * 32 / area
        for a, b, kind in layout.segments:
            if kind == "video":
                if spatial and b - a != frames * grid.shape[0]:
                    raise RuntimeError("H3 tile position layout does not match its video rows.")
                if spatial:
                    layout.position_ids[a:b, 1:] = grid.repeat(frames, 1).to(layout.position_ids)
                if self.video_times is not None:
                    origin = layout.position_ids[a, 0].clone()
                    times = layout.position_ids.new_tensor(self.video_times)
                    layout.position_ids[a:b, 0] = origin + times.repeat_interleave((b-a)//frames)
            elif kind == "audio":
                mid = a + (b - a) // 2
                if spatial:
                    layout.position_ids[a:mid, 2] = low
                    layout.position_ids[mid:b, 2] = high
                if self.video_times is not None:
                    layout.position_ids[a:b, 0] += self.audio_start
        payload["layout"] = layout
        kwargs["minimax_payload"] = payload
        return executor(x, timestep, context, transformer_options, **kwargs)


def check_inputs(guider, sigmas, latent, stage1_hw, stage2_hw, final_hw,
                 stage1_end, stage2_end, legacy=False, enable_stage2=True, enable_refine=True):
    values = sigmas.detach().cpu().float()
    if (values.ndim != 1 or len(values) < 2 or not bool(torch.isfinite(values).all())
            or not bool(((values[:-1] > 0) & (values[:-1] <= 1)).all())
            or float(values[-1]) != 0 or not bool((values[:-1] > values[1:]).all())):
        raise ValueError("Use a strictly decreasing H3 flow sigma schedule in (0,1], ending at 0, with at least 1 step.")
    if enable_stage2 and not 0 < stage1_end < (stage2_end if legacy else len(values) - 1):
        raise ValueError("Need at least one step in stage 1 and one step in stage 2.")
    if legacy and not (stage1_end if enable_stage2 else 0) < stage2_end < len(values) - 1:
        raise ValueError("Legacy continuation requires stage1_end < stage2_end < total sampling steps.")
    resolutions = [stage1_hw] + ([stage2_hw] if enable_stage2 else []) + ([final_hw] if enable_refine else [])
    for before, after in zip(resolutions, resolutions[1:]):
        if any(a < b for a, b in zip(after, before)) or after == before:
            raise ValueError("Each stage must increase resolution without shrinking either axis.")
    if "noise_mask" in latent:
        raise ValueError("H3 Progressive Tiled does not support noise_mask. Use an empty AV latent.")
    for group in guider.original_conds.values():
        for cond in group:
            if any(value is not None and (not isinstance(value, (list, tuple)) or len(value) > 0)
                   for value in (cond.get(key) for key in (
                       "minimax_keyframes", "control", "mask", "area", "hooks"))):
                raise ValueError("Use T2V or H3 Ref2V conditioning; keyframes/I2V, ControlNet, masks, areas and hooks are not supported.")


def transition(public, boundary_sigma, source_hw, target_hw, seed, helpers, family, x0):
    main, audio = family.to_internal(public, boundary_sigma)
    ratio = math.sqrt((target_hw[0] * target_hw[1]) / (source_hw[0] * source_hw[1]))
    kappa, sigma = helpers["flow"].aligned_sigma(boundary_sigma, ratio)
    main = helpers["spectral"].spectral_expand(main, target_hw, boundary_sigma, seed) * kappa
    audio = family.carry_extra(audio, boundary_sigma, sigma, "clock_reindex", x0)
    return family.join(main / sigma, audio / sigma).to(device="cpu"), sigma


def run_tiled_steps(guider, sampler, family, noise_state, sigmas, weighted_tiles,
                    coordinates, seed, on_tile, interrupt, on_preview=None, on_x0=None):
    """Each Euler step reads one immutable canvas and commits all tile results together."""
    state = noise_state.to(device="cpu")
    for step in range(len(sigmas) - 1):
        main, audio = family.split(state)
        height, width = main.shape[-2:]
        video_sum = torch.zeros_like(main, dtype=torch.float32, device="cpu")
        audio_sum = torch.zeros_like(audio, dtype=torch.float32, device="cpu")
        preview_video = torch.zeros_like(main, dtype=torch.float32, device="cpu") if on_preview or on_x0 else None
        preview_audio = torch.zeros_like(audio, dtype=torch.float32, device="cpu") if on_x0 else None
        for index, (tile, weight) in enumerate(weighted_tiles):
            interrupt()
            coordinates.tile = tile
            video_tile = main[..., tile.slices[0], tile.slices[1]].clone()
            tile_noise = family.join(video_tile, audio.clone())
            zeros = family.join(torch.zeros_like(video_tile), torch.zeros_like(audio))
            prediction = {}
            def capture_preview(step, x0, x, total):
                prediction["video"], prediction["audio"] = [part.to(device="cpu") for part in family.split(x0)]
            result = guider.sample(tile_noise, zeros, sampler, sigmas[step:step + 2],
                                   callback=capture_preview if on_preview or on_x0 else None, disable_pbar=True, seed=seed).to(device="cpu")
            if on_x0 and "audio" not in prediction:
                raise RuntimeError("Stage 2 tiles require the sampler's clean x0 callback.")
            video_result, audio_result = family.split(result)
            video_sum[..., tile.slices[0], tile.slices[1]] += video_result.float() * weight
            if preview_video is not None and "video" in prediction:
                preview_video[..., tile.slices[0], tile.slices[1]] += prediction["video"].float() * weight
            # A single audio update: average simultaneous predictions by each tile's
            # responsibility for the complete canvas, including normalized overlaps.
            audio_sum += audio_result.float() * (float(weight.sum()) / (height * width))
            if preview_audio is not None and "audio" in prediction:
                preview_audio += prediction["audio"].float() * (float(weight.sum()) / (height * width))
            on_tile(step, index)
            del result, video_result, audio_result, tile_noise, zeros, video_tile
        public = family.join(video_sum, audio_sum)
        if on_x0:
            on_x0(family.join(preview_video, preview_audio))
        if on_preview:
            on_preview(step, preview_video)
        next_sigma = float(sigmas[step + 1])
        if next_sigma == 0:
            return public
        main, audio = family.to_internal(public, next_sigma)
        state = family.join(main / next_sigma, audio / next_sigma)
    if len(sigmas) < 2:
        raise ValueError("Tiled stage needs at least one denoise step.")
    return public


def resize_video(video, target_hw):
    b, c, t, h, w = video.shape
    flat = video.transpose(1, 2).reshape(b * t, c, h, w)
    resized = F.interpolate(flat.float(), size=target_hw, mode="bilinear", align_corners=False)
    return resized.reshape(b, t, c, *target_hw).transpose(1, 2).contiguous()


def lock_low_frequencies(video, reference, cutoff_hw, spectral, strength):
    if strength == 0:
        return video
    coefficients = spectral.dct2(video)
    reference_coefficients = spectral.dct2(reference)
    h, w = cutoff_hw
    coefficients[..., :h, :w].lerp_(reference_coefficients[..., :h, :w], strength)
    return spectral.idct2(coefficients)


def add_global_video_reference(guider, video):
    """Give every tile the same completed full-frame video through native H3 reference tokens."""
    guider = copy(guider)
    reference = {"kind": "video", "latent_t": video.shape[2],
                 "latent_h": video.shape[3], "latent_w": video.shape[4],
                 "ref_audio_t": 0, "audio_latent": None, "latent": video}
    guider.original_conds = {
        name: [dict(cond, minimax_refs=list(cond.get("minimax_refs") or []) + [reference]) for cond in entries]
        for name, entries in guider.original_conds.items()}
    return guider


def stage2_reference(video, width, height):
    """Downsample a stage-2 clean estimate into a bounded, patch-aligned full-frame reference."""
    if width < 32 or height < 32:
        raise ValueError("Global reference width and height must be at least 32 pixels.")
    h, w = video.shape[-2:]
    max_h, max_w = max(2, height // 32 * 2), max(2, width // 32 * 2)
    scale = min(1., max_h / h, max_w / w)
    hw = (max(2, math.floor(h * scale / 2) * 2), max(2, math.floor(w * scale / 2) * 2))
    if hw == (h, w):
        return video
    b, c, t, _, _ = video.shape
    flat = video.transpose(1, 2).reshape(b*t, c, h, w)
    resized = F.interpolate(flat.float(), size=hw, mode="area").to(video.dtype)
    return resized.reshape(b,t,c,*hw).transpose(1,2).contiguous()


def run_anchored_tiles(guider, sampler, family, clean_video, clean_audio, noise,
                       sigmas, weighted_tiles, coordinates, helpers, cutoff_hw,
                       structure_lock, on_tile, interrupt, on_preview=None, video_noise=None):
    """Refine a completed full-frame video on a spatial grid, keeping its audio."""
    if video_noise is None:
        video_noise, _ = family.split(noise.generate_noise({"samples": family.join(
            torch.zeros_like(clean_video), torch.zeros_like(clean_audio))}).to(device="cpu"))
    q = float(sigmas[0])
    state = clean_video * (1 - q) + video_noise * q
    for step in range(len(sigmas) - 1):
        q = float(sigmas[step])
        next_q = float(sigmas[step + 1])
        video_sum = torch.zeros_like(clean_video)
        preview_video = torch.zeros_like(clean_video) if on_preview else None
        for index, (tile, weight) in enumerate(weighted_tiles):
            interrupt()
            coordinates.tile = tile
            tile_state = state[..., tile.slices[0], tile.slices[1]].clone()
            tile_noise = family.join(tile_state / q, torch.zeros_like(clean_audio))
            latent = family.join(torch.zeros_like(tile_state), clean_audio.clone())
            mask = family.join(torch.ones((1, 1, tile_state.shape[2], tile.h, tile.w)),
                               torch.zeros((1, 1, clean_audio.shape[2], clean_audio.shape[3])))
            prediction = {}
            def capture_preview(step, x0, x, total):
                prediction["video"] = family.split(x0)[0].to(device="cpu")
            result = guider.sample(tile_noise, latent, sampler, sigmas[step:step + 2],
                                   denoise_mask=mask, callback=capture_preview if on_preview else None, disable_pbar=True,
                                   seed=noise.seed).to(device="cpu")
            video_result, _ = family.split(result)
            # Native flow sampling returns public x/(1-sigma). Merge in the carried
            # state before projecting its low frequencies onto the shared video.
            video_sum[..., tile.slices[0], tile.slices[1]] += video_result.float() * ((1 - next_q) * weight)
            if preview_video is not None and "video" in prediction:
                preview_video[..., tile.slices[0], tile.slices[1]] += prediction["video"].float() * weight
            on_tile(step, index)
        reference = clean_video * (1 - next_q) + video_noise * next_q
        state = lock_low_frequencies(video_sum, reference, cutoff_hw,
                                     helpers["spectral"], structure_lock)
        if on_preview:
            on_preview(step, preview_video)
    return family.join(state, clean_audio.clone())


def run_progressive(noise, guider, sigmas, latent, *, stage1_width=864, stage1_height=480,
                    stage2_width=1920, stage2_height=1080, target_width=3840,
                    target_height=2160, tile_width=2048, tile_height=1152,
                    stage1_end=1, stage2_end=2, helpers, sampler, progress,
                    interrupt, coordinates_factory, tile_mode="model_upscale",
                    tile_denoise=0.05, tile_refine_steps=3, structure_lock=0.0,
                    global_context=False, upscale_video=None, stage_outputs=None,
                    tile_overlap=0.10, tile_coordinates="global", work_progress=None,
                    enable_stage2=True, enable_refine=True, stage2_tiled=False, refine_tiled=True,
                    stage2_tile_width=1024, stage2_tile_height=576,
                    global_reference_width=960, global_reference_height=544, on_preview=None,
                    stage_samplers=None, refine_sampler=None, refine_sigmas=None,
                    stage1_segmented=False, stage1_segment_seconds=5.0, stage1_context_frames=24,
                    stage2_segmented=False, stage2_segment_seconds=5.0, stage2_context_frames=24,
                    refine_segmented=False, refine_segment_seconds=5.0, refine_context_frames=24,
                    refine_guider_factory=None):
    family = helpers["av"].H3VideoFamily(guider)
    video, audio = family.split(latent["samples"])
    if torch.count_nonzero(video) or torch.count_nonzero(audio):
        raise ValueError("Prototype v0.1 requires an empty H3 AV latent, not a sampled latent.")
    if enable_refine and (target_width < 32 or target_height < 32):
        raise ValueError("Final pixel dimensions must be at least 32.")
    hw1 = patch_grid(stage1_height, stage1_width)
    hw2 = patch_grid(stage2_height, stage2_width) if enable_stage2 else hw1
    if not enable_refine:
        target_width, target_height = (stage2_width, stage2_height) if enable_stage2 else (stage1_width, stage1_height)
        tile_mode = "model_upscale"
    hw3 = patch_grid(target_height, target_width) if enable_refine else hw2
    tile_hw = patch_grid(tile_height, tile_width) if enable_refine and refine_tiled else hw3
    check_inputs(guider, sigmas, latent, hw1, hw2, hw3, stage1_end, stage2_end,
                 legacy=tile_mode == "speed_continuation_legacy", enable_stage2=enable_stage2, enable_refine=enable_refine)
    if tile_mode not in ("model_upscale", "anchored_refine", "speed_continuation_legacy"):
        raise ValueError("Unknown tile mode.")
    if tile_coordinates not in ("global", "native_local"):
        raise ValueError("Unknown tile coordinate mode.")
    if enable_refine and tile_mode != "speed_continuation_legacy" and upscale_video is None:
        raise ValueError("Connect Load Latent Upscale Model using minimax_h3_latent_upscaler_3d_bf16.safetensors. Direct bilinear H3 latent upscale has been removed from this path.")
    if enable_refine and (not 0 < tile_denoise < 1 or tile_refine_steps < 1 or not 0 <= structure_lock <= 1):
        raise ValueError("Need 0 < tile_denoise < 1, tile_refine_steps >= 1 and structure_lock in [0,1].")
    weighted_tiles = make_tile_weights(*hw3, *tile_hw, overlap=tile_overlap)
    working_sigmas = sigmas.detach().cpu().float().clone()
    anchored = tile_mode != "speed_continuation_legacy"
    full_end = len(sigmas) - 1 if anchored else stage2_end
    stages = ((stage1_end, hw1, hw2), (full_end, hw2, hw3)) if enable_stage2 else ((full_end, hw1, hw3),)
    base_hw = hw2
    stage_counts = [end - (stages[i-1][0] if i else 0) for i, (end, _, _) in enumerate(stages)]
    stage2_tiles = make_tile_weights(*hw2, *patch_grid(stage2_tile_height, stage2_tile_width), overlap=tile_overlap) if enable_stage2 and stage2_tiled else None
    tile_steps = (0 if tile_mode == "model_upscale" else tile_refine_steps) if anchored else len(sigmas) - 1 - stage2_end
    window_plans = [plan_windows(video.shape[2], audio.shape[-1], *values) for values in (
        (stage1_segmented, stage1_segment_seconds, stage1_context_frames),
        (enable_stage2 and stage2_segmented, stage2_segment_seconds, stage2_context_frames),
        (refine_segmented and tile_steps > 0, refine_segment_seconds, refine_context_frames))]
    generation_plans = window_plans[:2] if enable_stage2 else window_plans[:1]
    generation_work = sum(n * len(w) * (len(stage2_tiles) if i == 1 and stage2_tiles else 1) for i, (n, w) in enumerate(zip(stage_counts, generation_plans)))
    total_work = generation_work + tile_steps * len(weighted_tiles) * len(window_plans[2])
    route = f"Stage 1 {hw1[1]*16}x{hw1[0]*16}"
    if enable_stage2:
        route += f" -> Stage 2 {hw2[1]*16}x{hw2[0]*16}"
    if enable_refine:
        route += f" -> Stage 3 {tile_mode} ({'tiles' if refine_tiled else 'full frame'}) {hw3[1]*16}x{hw3[0]*16}"
    report = (f"Progressive; {route}; output {target_width}x{target_height}; "
              f"{len(weighted_tiles)} tiles ({len({t.y for t, _ in weighted_tiles})} rows x {len({t.x for t, _ in weighted_tiles})} cols) "
              f"{weighted_tiles[0][0].w*16}x{weighted_tiles[0][0].h*16}; min overlap {tile_overlap:.1%}; "
              f"mode {tile_mode}; tile coordinates {tile_coordinates}; stage steps {'/'.join(str(n) for n in stage_counts+[tile_steps])}; "
              f"{total_work} sampler-step calls; temporal segments Stage 1/Stage 2/Refine="
              f"{'/'.join(str(len(w)) for w in window_plans)} "
              f"(seconds={stage1_segment_seconds:g}/{stage2_segment_seconds:g}/{refine_segment_seconds:g}; "
              f"context decoded frames={stage1_context_frames}/{stage2_context_frames}/{refine_context_frames}).")
    report += f" Stage 2={'ON' if enable_stage2 else 'OFF'}; Stage 3={'ON' if enable_refine else 'OFF'}; Stage 2 tiles={len(stage2_tiles) if stage2_tiles else 'OFF'}; Stage 3 tiles={'ON' if refine_tiled else 'OFF'}."
    log.info("[H3 Progressive Tiled] %s", report)
    if work_progress is not None:
        work_progress(0, total_work, "H3 sampling", video.shape, audio.shape)
    shape = (*video.shape[:-2], *hw1)
    initial = latent.copy()
    initial["samples"] = family.join(torch.zeros(shape, dtype=video.dtype, device="cpu"),
                                      torch.zeros_like(audio, device="cpu"))
    state = noise.generate_noise(initial).to(device="cpu")
    capture = {}
    start = 0
    completed_work = 0
    for stage, (end, hw, next_hw) in enumerate(stages):
        interrupt()
        current_video, current_audio = family.split(state)
        zeros = family.join(torch.zeros_like(current_video), torch.zeros_like(current_audio))

        def callback(step, x0, x, total_steps):
            capture["x0"] = x0.to(device="cpu")
            if on_preview:
                on_preview(completed_work + step + 1, total_work, family.split(x0)[0])
            progress(completed_work + step + 1, total_work)
            if work_progress is not None:
                work_progress(completed_work + step + 1, total_work, f"H3 stage {stage+1}{segment_label} step {step+1}/{end-start} {hw[1]*16}x{hw[0]*16}",
                              current_video.shape, current_audio.shape)

        windows = generation_plans[stage]
        stage_sampler = stage_samplers[stage] if stage_samplers else sampler
        segment_label = ""
        capture.clear()
        def sample_stage(active_guider, active_state, active_zeros, active_coordinates=None):
            if stage != 1 or not stage2_tiles:
                return active_guider.sample(active_state, active_zeros, stage_sampler, working_sigmas[start:end+1],
                                           callback=callback, disable_pbar=True, seed=noise.seed).to(device="cpu")
            if active_coordinates is None:
                active_guider, active_coordinates = coordinates_factory(active_guider, hw)
            active_coordinates.mode = tile_coordinates
            def tile_done(step, index):
                done = completed_work + step * len(stage2_tiles) + index + 1
                progress(done, total_work)
                if work_progress is not None:
                    work_progress(done, total_work, f"H3 stage 2{segment_label} step {step+1}/{end-start} tile {index+1}/{len(stage2_tiles)}", current_video.shape, current_audio.shape)
            try:
                return run_tiled_steps(active_guider, stage_sampler, family, active_state, working_sigmas[start:end+1],
                    stage2_tiles, active_coordinates, noise.seed, tile_done, interrupt,
                    on_preview=(lambda step, vv: on_preview(completed_work+(step+1)*len(stage2_tiles), total_work, vv)) if on_preview else None,
                    on_x0=lambda x0: capture.update(x0=x0))
            finally:
                active_coordinates.tile = None
        stage_work = (end-start) * (len(stage2_tiles) if stage == 1 and stage2_tiles else 1)
        if len(windows) == 1:
            public = sample_stage(guider, state, zeros)
            completed_work += stage_work
        else:
            segment_guider, segment_coordinates = coordinates_factory(guider, hw)
            assembly = TemporalAssembly(family, state, windows)
            clean_assembly = TemporalAssembly(family, state, windows)
            try:
                for index, window in enumerate(windows):
                    interrupt()
                    set_window_coordinates(segment_coordinates, window)
                    segment_label = f" segment {index+1}/{len(windows)}"
                    capture.clear()
                    piece_state = slice_av(family, state, window)
                    current_video, current_audio = family.split(piece_state)
                    piece = sample_stage(segment_guider, piece_state, slice_av(family, zeros, window), segment_coordinates)
                    assembly.add(index, piece)
                    if capture.get("x0") is None:
                        raise RuntimeError("Segmented H3 sampling requires the sampler's clean x0 callback.")
                    clean_assembly.add(index, capture["x0"])
                    completed_work += stage_work
                public = assembly.finish()
                capture["x0"] = clean_assembly.finish()
            finally:
                clear_window_coordinates(segment_coordinates)
            del assembly, clean_assembly
            if on_preview:
                on_preview(completed_work, total_work, family.split(capture["x0"])[0])
        if stage == len(stages)-1 and global_context and tile_mode == "anchored_refine":
            reference_video, _ = family.split(public)
            reference_kind = f"completed stage {stage+1}"
            global_video = stage2_reference(reference_video, global_reference_width, global_reference_height)
            reference_report = f"Global reference from {reference_kind}, {global_video.shape[-1]*16}x{global_video.shape[-2]*16}, {global_video.shape[2]} latent frames."
            report += " " + reference_report
            log.info("[H3 Progressive Tiled] %s", reference_report)
        if anchored and stage == len(stages)-1:
            clean_video, clean_audio = family.split(public)
            if stage_outputs is not None:
                base = latent.copy()
                base["samples"] = public
                base["h3_target_size"] = (hw[1]*16, hw[0]*16)
                stage_outputs["base_latent"] = base
            clean_video = upscale_video(clean_video, hw3).to(device="cpu") if enable_refine else clean_video
            if stage_outputs is not None:
                upscaled = finish_output(family.join(clean_video, clean_audio), latent, target_height, target_width, family)
                stage_outputs["upscaled_latent"] = upscaled
            break
        boundary_sigma = float(working_sigmas[end])
        state, new_sigma = transition(public, boundary_sigma, hw, next_hw,
                                       int(noise.seed) + 10000 + stage, helpers, family,
                                       capture.get("x0"))
        working_sigmas[end] = new_sigma
        start = end
    if tile_mode == "model_upscale":
        samples = family.join(clean_video, clean_audio)
        progress(total_work, total_work)
        if on_preview:
            on_preview(total_work, total_work, clean_video)
        report += " Native H3 learned latent upscale; no tile denoise, no synthetic references, no frequency projection." if enable_refine else " Stage 3 skipped; output at the last enabled generation resolution."
        return finish_output(samples, latent, target_height, target_width, family), report
    refine_guider = refine_guider_factory(guider) if refine_guider_factory is not None else guider
    tiled_guider, coordinates = coordinates_factory(refine_guider, hw3)
    coordinates.mode = tile_coordinates
    try:
        refine_offset = generation_work
        segment_label = ""
        def on_tile(step, tile):
            done = refine_offset + step * len(weighted_tiles) + tile + 1
            progress(done, total_work)
            if work_progress is not None:
                current = weighted_tiles[tile][0]
                work_progress(done, total_work, f"H3 refine{segment_label} {step+1}/{tile_steps} tile {tile+1}/{len(weighted_tiles)}",
                              (*video.shape[:2], window.end-window.start, current.h, current.w),
                              (*audio.shape[:-1], window.audio_end-window.audio_start))
        def tile_preview(step, video):
            on_preview(refine_offset + (step+1)*len(weighted_tiles), total_work, video)
        if anchored:
            if refine_sigmas is None:
                refine_sigmas = torch.linspace(float(tile_denoise), 0., tile_refine_steps + 1)
            report += f" Detail sigmas: {', '.join(f'{float(s):.6f}' for s in refine_sigmas)}; structure_lock={structure_lock}; shared full-frame reference={global_context}; audio frozen; stage2_end ignored in anchored mode."
        windows = window_plans[2]
        template = family.join(clean_video, clean_audio) if anchored else state
        assembly = TemporalAssembly(family, template, windows) if len(windows) > 1 else None
        full_video_noise = None
        if anchored and assembly is not None:
            full_video_noise, _ = family.split(noise.generate_noise({"samples": family.join(
                torch.zeros_like(clean_video), torch.zeros_like(clean_audio))}).to(device="cpu"))
        for index, window in enumerate(windows):
            interrupt()
            segment_label = f" segment {index+1}/{len(windows)}" if assembly is not None else ""
            if assembly is not None:
                set_window_coordinates(coordinates, window)
            active_guider = tiled_guider
            if anchored:
                vv = clean_video[:, :, window.start:window.end].clone() if assembly is not None else clean_video
                aa = clean_audio[..., window.audio_start:window.audio_end].clone() if assembly is not None else clean_audio
                if global_context:
                    reference = global_video[:, :, window.start:window.end].clone() if assembly is not None else global_video
                    active_guider = add_global_video_reference(active_guider, reference)
                samples = run_anchored_tiles(
                    active_guider, refine_sampler if refine_sampler is not None else sampler, family, vv, aa, noise,
                    refine_sigmas, weighted_tiles, coordinates, helpers, base_hw,
                    structure_lock, on_tile, interrupt, on_preview=tile_preview if on_preview else None,
                    video_noise=full_video_noise[:, :, window.start:window.end].clone() if full_video_noise is not None else None)
            else:
                samples = run_tiled_steps(
                    active_guider, refine_sampler if refine_sampler is not None else sampler, family,
                    slice_av(family, state, window) if assembly is not None else state, working_sigmas[stage2_end:],
                    weighted_tiles, coordinates, noise.seed, on_tile, interrupt, on_preview=tile_preview if on_preview else None)
            if assembly is not None:
                assembly.add(index, samples)
            refine_offset += tile_steps * len(weighted_tiles)
        if assembly is not None:
            samples = assembly.finish()
            if anchored:
                samples = family.join(family.split(samples)[0], clean_audio.clone())
            if on_preview:
                on_preview(total_work, total_work, family.split(samples)[0])
    finally:
        coordinates.tile = None
        clear_window_coordinates(coordinates)
    report += " Sigmas: " + ", ".join(f"{float(s):.6f}" for s in working_sigmas)
    return finish_output(samples, latent, target_height, target_width, family), report


def finish_output(samples, latent, target_height, target_width, family):
    main, audio = family.split(samples)
    main = main[..., :math.ceil(target_height / 16), :math.ceil(target_width / 16)].clone()
    output = latent.copy()
    for key in ("noise_mask", "downscale_ratio_spacial", "downscale_ratio_temporal"):
        output.pop(key, None)
    output["samples"] = family.join(main, audio).to(device="cpu")
    output["h3_target_size"] = (target_width, target_height)
    return output
