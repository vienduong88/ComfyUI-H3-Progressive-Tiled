import json
import math
from pathlib import Path

PRESETS = json.loads((Path(__file__).parent / "web" / "presets.json").read_text(encoding="utf-8"))


def apply_preset(name, settings, model_name):
    if name == "Custom":
        return dict(settings), model_name
    if name not in PRESETS:
        raise ValueError(f"Unknown H3 preset: {name}")
    values = dict(PRESETS[name])
    model_name = values.pop("upscale_model_name")
    return dict(settings, **values), model_name


# User presets contain settings only, never connections or routing controls.
PRESET_FIELDS = set().union(*(values.keys() for values in PRESETS.values())) | {
    "enable_stage2", "enable_refine", "stage2_tiled", "refine_tiled", "stage2_tile_width", "stage2_tile_height",
    "preview_mode", "preview_max_size", "preview_every", "preview_frame", "preview_device",
    "stage1_sampler", "stage2_sampler", "stage1_scheduler", "stage2_scheduler",
    "refine_sampler", "refine_scheduler",
    "refine_sharp_enabled", "refine_sharp_lora", "refine_sharp_strength",
    "refine_ic_enabled", "refine_ic_lora", "refine_ic_strength",
    *[f"{stage}_{field}" for stage in ("stage1", "stage2", "refine")
      for field in ("segmented", "segment_seconds", "context_frames")],
}


def shot_duration(latent, override=0):
    if not math.isfinite(override) or override < 0:
        raise ValueError("Shot seconds must be finite and >= 0 (0 reads the latent).")
    if override > 0:
        return override, "shot seconds input"
    samples = latent["samples"]
    if not getattr(samples, "is_nested", False):
        raise ValueError("Auto preset requires an H3 AV latent or explicit shot seconds.")
    video, audio = samples.unbind()
    if video.ndim != 5 or audio.ndim != 4:
        raise ValueError("Auto preset expects H3 video/audio latent shapes.")
    # Inverse of native H3 temporal_shape: 17k+5 frames -> 5k+2 tokens.
    from comfy_extras.nodes_minimax_h3 import FPS, AUDIO_LATENT_FPS
    tokens = video.shape[2]
    if tokens >= 2 and (tokens-2) % 5 == 0:
        return (5+17*((tokens-2)//5)) / FPS, "latent frames at H3 FPS"
    return audio.shape[-1] / AUDIO_LATENT_FPS, "audio latent duration"


def resolve_preset(settings, latent, model_name):
    settings = dict(settings)
    manual = settings.pop("preset", "Custom")
    enabled = settings.pop("auto_preset_enabled", False)
    threshold = settings.pop("auto_preset_seconds", 5.0)
    before = settings.pop("auto_preset_before", "Saved: 1080p Superfast")
    after = settings.pop("auto_preset_after", "Saved: 1080p Superfast + Tile")
    duration_override = settings.pop("auto_shot_seconds", 5.0)
    payload = settings.pop("auto_preset_data", "{}")
    if not enabled:
        values, model_name = apply_preset(manual, settings, model_name)
        return values, model_name, "Auto preset OFF; manual preset=" + manual + "."
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("Auto preset threshold must be finite and >= 0.")
    seconds, source = shot_duration(latent, duration_override)
    selected = before if seconds <= threshold else after
    if selected == "Saved: 1080p Superfast +Tile":
        selected = "Saved: 1080p Superfast + Tile"
    if selected.startswith("Saved: "):
        if not isinstance(payload, str) or len(payload) > 1024*1024:
            raise ValueError("Auto preset snapshot must be JSON under 1 MB.")
        try:
            library = json.loads(payload)
        except (ValueError, TypeError) as error:
            raise ValueError("Invalid auto preset JSON snapshot.") from error
        name = selected[7:]
        values = library.get(name) if isinstance(library, dict) else None
        if not isinstance(values, dict):
            raise ValueError(f"Auto preset '{name}' is missing. Choose an existing saved preset in Settings and queue again.")
        unknown = set(values) - PRESET_FIELDS
        if unknown:
            raise ValueError(f"Unsupported auto preset fields: {sorted(unknown)}")
        if any(type(v) not in (str, int, float, bool) or (isinstance(v, float) and not math.isfinite(v)) for v in values.values()):
            raise ValueError("Auto preset values must be finite numbers, strings or booleans.")
        values = dict(values)
        model_name = values.pop("upscale_model_name", model_name)
        settings.update(values)
    else:
        settings, model_name = apply_preset(selected, settings, model_name)
    branch = "Before" if seconds <= threshold else "After"
    return settings, model_name, f"Auto preset ON: {seconds:.6f}s ({source}) {('<= ' if seconds <= threshold else '> ')}{threshold:g}s; {branch}={selected}."
