"""SmolVLA fine-tuning entry point: lerobot's trainer (lerobot.scripts.lerobot_train) with two patches.

1. Trainable weights in float32.  lerobot loads SmolVLA in bfloat16 and trains it with plain AdamW (use_amp
   false, no float32 master copy), so an update smaller than ~0.4 % of a weight is rounded away.  In
   smolvla_taska_v4ph only 1 % of the expert's bf16 weights changed at all over 2000 steps after step 30k
   (the float32 ones: 98.7 %).  The trainable parameters are cast to float32 before the optimizer is built;
   the frozen VLM stays bf16.  Checkpoints store them in float32 and inference loads them back into the
   bf16 model.  --keep_bf16 restores lerobot's behaviour (runs up to smolvla_taska_v4ph).
   --vlm_fp32 casts the frozen VLM to float32 too: Turing GPUs (RTX 2080 Ti, TITAN RTX) have no bf16 tensor
   cores, so a bf16 matmul there runs at ~half the float32 speed (measured 3.0 vs 5.7 TFLOPS on a 2080 Ti).
2. Vision encoder training.  --policy.freeze_vision_encoder=false together with --policy.train_expert_only=true
   trains the vision encoder (SigLIP) and the connector next to the action expert, the language model frozen.
   lerobot has no such mode: train_expert_only freezes the whole VLM, vision encoder included, and
   train_expert_only=false unfreezes the language model too.  --vision_lr sets their learning rate (default:
   the policy lr); they follow the same warmup + cosine schedule as the expert.  --vision_grad_ckpt recomputes
   the vision encoder activations in the backward pass (batch 16 does not fit an 11 GB RTX 2080 Ti without it).
3. Continuing from one of our checkpoints (--policy.path=<checkpoint>/pretrained_model): lerobot builds the model in
   bfloat16 and loads the float32 checkpoint into it, rounding the weights (up to 0.4 %).  --init_fp32
   <checkpoint>/pretrained_model/model.safetensors copies the exact float32 values back once the parameters
   are float32 (before the optimizer is built).

usage: python scripts/train_smolvla.py [--vision_lr 1e-5] [--vision_grad_ckpt] [--vlm_fp32] [--keep_bf16]
                                      [--init_fp32 model.safetensors] <lerobot_train arguments>
"""
import functools
import logging
import sys

import torch

from lerobot.policies.smolvla import modeling_smolvla, smolvlm_with_expert
from lerobot.scripts import lerobot_train

VISION_PARTS = ("vision_model", "connector")


def pop_arg(argv: list[str], name: str, with_value: bool):
    """Remove --name / --name=value / --name value from argv; return the value (True for a flag, None if absent)."""
    for i, a in enumerate(argv):
        if a == name:
            del argv[i]
            return argv.pop(i) if with_value else True
        if with_value and a.startswith(name + "="):
            del argv[i]
            return a.split("=", 1)[1]
    return None


def patch(vision_lr: float | None, fp32: bool, vision_grad_ckpt: bool, vlm_fp32: bool,
          init_fp32: str | None = None) -> None:
    model_cls = smolvlm_with_expert.SmolVLMWithExpertModel
    set_requires_grad, train = model_cls.set_requires_grad, model_cls.train

    def train_vision(self) -> bool:
        return not self.freeze_vision_encoder and self.train_expert_only

    def set_requires_grad_vision(self):
        set_requires_grad(self)
        if train_vision(self):
            vlm = self.get_vlm_model()
            for module in (vlm.vision_model, vlm.connector):
                for p in module.parameters():
                    p.requires_grad = True
            if vision_grad_ckpt:
                for layer in vlm.vision_model.encoder.layers:
                    layer.gradient_checkpointing = True
                    layer._gradient_checkpointing_func = functools.partial(
                        torch.utils.checkpoint.checkpoint, use_reentrant=False)

    def train_mode(self, mode: bool = True):
        train(self, mode)
        if train_vision(self) and vision_grad_ckpt:
            # the encoder layers checkpoint only in training mode (attention dropout is 0: no other change)
            self.get_vlm_model().vision_model.train(mode)
        return self

    def get_optim_params(self):
        vision, rest = [], []
        for name, p in self.named_parameters():
            if vlm_fp32 and p.dtype != torch.float32:
                p.data = p.data.float()
            if not p.requires_grad:
                continue
            if fp32 and p.dtype != torch.float32:
                p.data = p.data.float()
            (vision if any(f".{k}." in name for k in VISION_PARTS) else rest).append(p)
        if init_fp32:
            from safetensors.torch import load_file
            exact = load_file(init_fp32)
            n = 0
            with torch.no_grad():
                for name, p in self.named_parameters():
                    if name in exact and p.dtype == torch.float32:
                        p.data.copy_(exact[name].to(device=p.device, dtype=torch.float32))
                        n += 1
            logging.info(f"init_fp32: exact float32 values for {n} of {len(exact)} tensors from {init_fp32}")
        lr = self.config.optimizer_lr
        groups = [{"params": rest}]
        if vision:
            groups.append({"params": vision, "lr": vision_lr or lr})
        dtypes = sorted({str(p.dtype) for g in groups for p in g["params"]})
        logging.info(
            f"optimizer groups: expert {sum(p.numel() for p in rest) / 1e6:.1f}M (lr {lr}), vision encoder + "
            f"connector {sum(p.numel() for p in vision) / 1e6:.1f}M (lr {vision_lr or lr}); trainable dtypes {dtypes}"
        )
        return groups

    model_cls.set_requires_grad = set_requires_grad_vision
    model_cls.train = train_mode
    modeling_smolvla.SmolVLAPolicy.get_optim_params = get_optim_params


def main():
    vision_lr = pop_arg(sys.argv, "--vision_lr", with_value=True)
    keep_bf16 = pop_arg(sys.argv, "--keep_bf16", with_value=False)
    vision_grad_ckpt = pop_arg(sys.argv, "--vision_grad_ckpt", with_value=False)
    vlm_fp32 = pop_arg(sys.argv, "--vlm_fp32", with_value=False)
    init_fp32 = pop_arg(sys.argv, "--init_fp32", with_value=True)
    patch(float(vision_lr) if vision_lr is not None else None, fp32=not keep_bf16,
          vision_grad_ckpt=bool(vision_grad_ckpt), vlm_fp32=bool(vlm_fp32), init_fp32=init_fp32)
    lerobot_train.main()


if __name__ == "__main__":
    main()
