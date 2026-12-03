"""Local HuggingFace vision-language model (Qwen2.5-VL by default), loaded once and shared by the
monitor reader and the progress judge (one 7B model is ~16 GB in bf16).

The image resolution setting depends on the model family: Qwen-VL processors take ``min_pixels`` /
``max_pixels``; Gemma 4 takes ``max_soft_tokens`` per image (70, 140, 280, 560 or 1120; one token covers
48x48 px, so 1120 ~ 2.6 MP)."""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np


class HFVLMBackend:
    """``device``: a torch device ("cuda", "cuda:1") for a single GPU, "auto" to split the layers
    over every visible GPU (``max_memory`` caps each, e.g. {0: "9GiB", 1: "11GiB"}), or an explicit
    device map {module name: GPU index} (e.g. Gemma 4 E4B, whose 5.6 GB per-layer embedding table "auto"
    cannot place next to a shared GPU without offloading it to the CPU)."""

    def __init__(self, model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct", device: str | Dict = "cuda",
                 dtype: str = "bfloat16", min_pixels: int = 256 * 28 * 28, max_pixels: int = 1280 * 28 * 28,
                 max_memory: Optional[Dict] = None, max_soft_tokens: Optional[int] = 1120):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.model_id = model_id
        self.device = device
        torch_dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
        self.images_kwargs = {}
        if "gemma" in model_id.lower():
            self.processor = AutoProcessor.from_pretrained(model_id)
            if max_soft_tokens:
                self.images_kwargs = dict(max_soft_tokens=int(max_soft_tokens))
        else:
            self.processor = AutoProcessor.from_pretrained(model_id, min_pixels=int(min_pixels),
                                                           max_pixels=int(max_pixels))
        device_map = dict(device) if isinstance(device, dict) else "auto" if device == "auto" else {"": device}
        kwargs = dict(device_map=device_map)
        if max_memory:
            kwargs["max_memory"] = dict(max_memory)
        try:
            self.model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch_dtype, **kwargs)
        except TypeError:   # transformers < 4.56 spelling
            self.model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=torch_dtype, **kwargs)
        self.model.eval()

    def generate(self, images: Sequence[np.ndarray], prompt: str, max_new_tokens: int = 256) -> str:
        """Greedy decode for one prompt.  Several images are labelled "Image 1:", "Image 2:", ..."""
        import torch
        from PIL import Image

        pils = [Image.fromarray(np.ascontiguousarray(im)).convert("RGB") for im in images]
        content = []
        if not pils:
            pass
        elif len(pils) == 1:
            content.append({"type": "image"})
        else:
            for i in range(len(pils)):
                content += [{"type": "text", "text": f"Image {i + 1}:"}, {"type": "image"}]
        content.append({"type": "text", "text": prompt})
        text = self.processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                                  add_generation_prompt=True)
        kwargs = dict(images_kwargs=self.images_kwargs) if pils and self.images_kwargs else {}
        inputs = self.processor(text=[text], images=pils or None, return_tensors="pt", **kwargs).to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=int(max_new_tokens), do_sample=False)
        new_tokens = out[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()


    def text_generate(self, prompt: str, max_new_tokens: int = 256) -> str:
        return self.generate([], prompt, max_new_tokens)


def make_vlm_backend(vlm_cfg: Optional[dict] = None, **overrides) -> HFVLMBackend:
    cfg = dict(vlm_cfg or {})
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return HFVLMBackend(
        model_id=cfg.get("model_id", "Qwen/Qwen2.5-VL-7B-Instruct"), device=cfg.get("device", "cuda"),
        dtype=cfg.get("dtype", "bfloat16"), min_pixels=cfg.get("min_pixels", 256 * 28 * 28),
        max_pixels=cfg.get("max_pixels", 1280 * 28 * 28), max_memory=cfg.get("max_memory"),
        max_soft_tokens=cfg.get("max_soft_tokens", 1120),
    )
