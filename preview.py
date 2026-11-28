"""Use ComfyUI's configured latent preview method without changing sampling."""
import logging
import time
import torch
import torch.nn.functional as F
import comfy.utils
from comfy.sd import VAE
import folder_paths
import latent_preview


class SamplerPreview:
    def __init__(self, model, mode="ComfyUI", max_size=512, interval=1, frame="middle", device="auto"):
        self.model = model
        self.callback = None
        self.disabled = False
        self.mode = mode
        self.max_size = max_size
        self.interval = max(1, interval)
        self.frame = frame
        self.device = device
        self.vae = None
        self.pbar = None
        self.event_count = 0
        self.last_signature = None

    def tiny_preview(self, done, total, video):
        if self.vae is None:
            path = folder_paths.get_full_path_or_raise("vae_approx", "taeh3.safetensors")
            state = comfy.utils.load_torch_file(path, safe_load=True)
            weight = state.get("decoder.1.weight")
            if weight is None or weight.shape[1] != 24:
                raise ValueError("TAEH3 preview needs the 24-channel taeh3 checkpoint, not another model's tiny VAE.")
            device = torch.device("cpu") if self.device == "cpu" else torch.device(self.model.load_device)
            dtype = torch.float16 if device.type == "cuda" else torch.float32
            self.vae = VAE(sd=state, device=device, dtype=dtype)
            self.vae.throw_exception_if_invalid()
            self.vae.first_stage_model.show_progress_bar = False
            self.pbar = comfy.utils.ProgressBar(total)
            logging.info("[H3 Preview] %s: taeh3 on %s, max edge %d; every %d preview events.",self.mode,device,self.max_size,self.interval)
        count = video.shape[2]
        index = {"first":0,"middle":count//2,"last":count-1}.get(self.frame,0)
        if self.frame == "cycle":
            index = (self.event_count-1) % count
        sample = video[:1,:,index:index+1].detach()
        h,w = sample.shape[-2:]
        limit = self.max_size if self.mode == "TAEH3 Clear" else min(self.max_size,384)
        factor = min(1., limit / (max(h,w)*16))
        hw = (max(1,round(h*factor)),max(1,round(w*factor)))
        if hw != (h,w):
            sample = F.interpolate(sample[:,:,0].float(),size=hw,mode="area").unsqueeze(2)
        started = time.perf_counter()
        pixels = self.vae.decode(sample)[0][0].detach()
        image = latent_preview.preview_to_image(pixels, do_scale=False)
        self.pbar.update_absolute(done,total,("JPEG",image,self.max_size))
        logging.debug("[H3 Preview] frame %d/%d %dx%d, %.3fs",index+1,count,image.width,image.height,time.perf_counter()-started)

    def __call__(self, done, total, video):
        if self.disabled:
            return
        self.event_count += 1
        signature = tuple(video.shape[-2:])
        if (self.event_count-1) % self.interval and done < total and signature == self.last_signature:
            return
        self.last_signature = signature
        try:
            if self.mode != "ComfyUI":
                self.tiny_preview(done,total,video)
                return
            if self.callback is None:
                self.callback = latent_preview.prepare_callback(self.model, total)
            self.callback(done - 1, video, video, total)
        except Exception:
            if self.mode != "ComfyUI":
                logging.exception("[H3 Preview] Tiny preview failed; falling back to the configured ComfyUI preview.")
                self.mode = "ComfyUI"
                self.vae = None
                self.callback = None
                self.last_signature = None
                self(done,total,video)
            else:
                self.disabled = True
                logging.exception("[H3 Progressive] Preview failed and was disabled for this run; sampling continues.")
