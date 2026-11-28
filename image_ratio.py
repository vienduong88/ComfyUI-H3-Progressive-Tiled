"""Spatial crop and resize for IMAGE tensors and frame batches."""
import torch.nn.functional as F
from comfy_api.latest import io

RATIOS = ["16:9", "9:16", "1:1", "4:3", "3:4", "21:9", "9:21", "3:2", "2:3", "4:5", "5:4"]


def crop_resize_ratio(images, ratio="16:9", resize_enabled=False, long_side=1024,
                      scale_method="bilinear", crop_position="center"):
    if images.ndim != 4 or ratio not in RATIOS:
        raise ValueError("Use an IMAGE batch [frames,height,width,channels] and a supported ratio.")
    _, height, width, _ = images.shape
    p, q = map(int, ratio.split(":"))
    if width*q > height*p:
        crop_h, crop_w = height, max(1,min(width,round(height*p/q)))
    else:
        crop_w, crop_h = width, max(1,min(height,round(width*q/p)))
    anchors = {"center":(.5,.5),"top":(.5,0.),"bottom":(.5,1.),"left":(0.,.5),"right":(1.,.5)}
    if crop_position not in anchors:
        raise ValueError("Select a supported crop position.")
    ax, ay = anchors[crop_position]
    x,y = round((width-crop_w)*ax),round((height-crop_h)*ay)
    result = images[:,y:y+crop_h,x:x+crop_w,:]
    out_h,out_w = crop_h,crop_w
    if resize_enabled:
        if long_side < 1:
            raise ValueError("Long side must be positive.")
        out_w,out_h = (long_side,max(1,round(long_side*q/p))) if p>=q else (max(1,round(long_side*p/q)),long_side)
        if (out_h,out_w)!=(crop_h,crop_w):
            options = {"align_corners":False,"antialias":True} if scale_method in ("bilinear","bicubic") else {}
            result = F.interpolate(result.movedim(-1,1).float(),size=(out_h,out_w),mode=scale_method,**options).movedim(1,-1).to(images.dtype)
    report = f"{width}x{height} -> crop {crop_w}x{crop_h} at ({x},{y}) -> {out_w}x{out_h}; ratio {ratio}; {images.shape[0]} frames."
    return result.contiguous(),out_w,out_h,report


class H3ImageCropResizeRatio(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="H3ImageCropResizeRatio",display_name="Crop & Resize Image by Ratio",category="image/transform",
            description="Crop images/frame batches to a chosen ratio. Default: largest center crop 16:9 fitting the source. Optional long-side resize. Same crop for all frames, no frame mixing. Pixel rounding may differ by one pixel from the mathematical ratio.",
            inputs=[io.Image.Input("images"),io.Combo.Input("ratio",options=RATIOS,default="16:9"),
                    io.Boolean.Input("resize_enabled",default=False),
                    io.Int.Input("long_side",default=1024,min=16,max=16384,step=1),
                    io.Combo.Input("scale_method",options=["bilinear","bicubic","area","nearest-exact"],default="bilinear"),
                    io.Combo.Input("crop_position",options=["center","top","bottom","left","right"],default="center")],
            outputs=[io.Image.Output(),io.Int.Output(display_name="width"),io.Int.Output(display_name="height"),io.String.Output(display_name="report")])

    @classmethod
    def execute(cls,images,ratio="16:9",resize_enabled=False,long_side=1024,scale_method="bilinear",crop_position="center"):
        return io.NodeOutput(*crop_resize_ratio(images,ratio,resize_enabled,long_side,scale_method,crop_position))
