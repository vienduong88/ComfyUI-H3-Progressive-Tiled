"""Spatial-only H3 AV latent resizing for reduced-resolution audio refinement."""
import math

import torch.nn.functional as F
import comfy.nested_tensor
from comfy_api.latest import io


def resize_spatial(video, hw, method):
    b, c, t, h, w = video.shape
    flat = video.transpose(1, 2).reshape(b * t, c, h, w)
    options = {"align_corners": False, "antialias": True} if method in ("bilinear", "bicubic") else {}
    resized = F.interpolate(flat.float(), size=hw, mode=method, **options).to(dtype=video.dtype)
    return resized.reshape(b, t, c, *hw).transpose(1, 2).contiguous()


def resize_av(latent, side_length, side, scale_method):
    samples = latent["samples"]
    if not getattr(samples, "is_nested", False):
        raise ValueError("H3 AV Resize needs a nested video+audio latent.")
    streams = samples.unbind()
    if len(streams) != 2:
        raise ValueError("H3 AV Resize needs exactly two streams: video and audio.")
    video, audio = streams
    if video.ndim != 5 or audio.ndim != 4:
        raise ValueError("Expected video [B,C,T,H,W] and audio [B,C,2,T].")
    h, w = video.shape[-2:]
    dimensions = {"Width": w, "Height": h, "Longest": max(h, w), "Shortest": min(h, w)}
    if side not in dimensions or side_length < 1:
        raise ValueError("Select Width, Height, Longest or Shortest and a positive pixel side length.")
    ratio = side_length / (dimensions[side] * 16)
    # Even latent axes match H3's 2x2 patch grid, with no zero-sized output.
    hw = (max(2, math.floor(h * ratio / 2 + 0.5) * 2),
          max(2, math.floor(w * ratio / 2 + 0.5) * 2))
    out = latent.copy()
    resized = video if (h, w) == hw else resize_spatial(video, hw, scale_method)
    out["samples"] = comfy.nested_tensor.NestedTensor((resized, audio))
    out["h3_target_size"] = (hw[1]*16, hw[0]*16)
    if "noise_mask" in latent:
        masks = latent["noise_mask"]
        if not getattr(masks, "is_nested", False) or len(masks.unbind()) != 2:
            raise ValueError("Resize requires an H3 nested video/audio noise mask; a plain image mask is unsupported.")
        video_mask, audio_mask = masks.unbind()
        if video_mask.ndim != 5:
            raise ValueError("H3 video noise mask must be [B,1,T,H,W].")
        out["noise_mask"] = comfy.nested_tensor.NestedTensor((
            resize_spatial(video_mask, hw, "nearest-exact"), audio_mask))
    report = (f"Video {w*16}x{h*16} -> {hw[1]*16}x{hw[0]*16}; "
              f"{video.shape[2]} latent frames unchanged; audio unchanged. Spatial interpolation only.")
    return out, report


class H3AVLatentScaleToSide(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3AVLatentScaleToSide",
            display_name="H3 AV Latent Scale to Side",
            category="latent/minimax",
            description="Resize only the video spatial axes of an H3 AV latent. Keeps every latent frame and the original audio tensor. Pixel sizes align to 32; useful before audio refinement. This changes the video latent, so retain the original high-resolution branch separately.",
            inputs=[io.Latent.Input("latent"),
                    io.Int.Input("side_length", default=960, min=32, max=8192, step=32),
                    io.Combo.Input("side", options=["Longest", "Shortest", "Width", "Height"], default="Longest"),
                    io.Combo.Input("scale_method", options=["area", "bilinear", "bicubic", "nearest-exact"], default="area")],
            outputs=[io.Latent.Output(display_name="latent"), io.String.Output(display_name="report")])

    @classmethod
    def execute(cls, latent, side_length, side, scale_method):
        output, report = resize_av(latent, side_length, side, scale_method)
        return io.NodeOutput(output, report)


class H3CropToTarget(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="H3CropToTarget", display_name="H3 Crop Decoded Frames to Target",
                         category="image/minimax",
                         description="Remove bottom/right VAE padding using the target size stored by Progressive. For Full HD, crops 1920x1088 to 1920x1080 without rescaling.",
                         inputs=[io.Image.Input("images"), io.Latent.Input("latent")],
                         outputs=[io.Image.Output()])

    @classmethod
    def execute(cls, images, latent):
        width, height = latent.get("h3_target_size", (images.shape[2], images.shape[1]))
        if width > images.shape[2] or height > images.shape[1]:
            raise ValueError("Decoded frames are smaller than the requested latent target size.")
        return io.NodeOutput(images[:, :height, :width].contiguous())
