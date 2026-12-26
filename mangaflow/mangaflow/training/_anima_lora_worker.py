"""Standalone Rectified-Flow Anima DiT Character Micro-LoRA Training Worker.

Executed by ComfyUI's own Python interpreter (`comfyui_python`) as an isolated subprocess so MangaFlow
never requires installing PyTorch/ComfyUI into its own venv and NEVER modifies any file inside ComfyUI.

Design verified empirically on RTX 3090 24GB + ComfyUI 0.37+ (`oneObsessionBranch_matureAnimaV1`):
- Patches `comfy.quant_ops.ck.*` strictly in-memory inside this ephemeral training process to
  `comfy_kitchen.backends.eager.*` so 100% of Anima DiT RoPE/AdaLN blocks have exact PyTorch autograd.
- Encodes every training crop individually via `qwen_image_vae` (avoiding 3D video temporal batching!).
- Pre-computes frozen `qwen_3_06b_base` + `llm_adapter` embeddings once before the training loop.
- Trains strictly the 280 official Anima Kohya DiT Linear layers (`blocks.{0..27}.{self_attn,cross_attn,mlp}`)
  with `rank=r, alpha=a`, gradient checkpointing, and Rectified-Flow velocity MSE loss with logit-normal timesteps.
- Exports exact official Kohya `lora_unet_blocks_*` `.safetensors` compatible with both `LoraLoaderModelOnly`
  and ComfyUI's regional `CreateHookLoraModelOnly` + `ConditioningSetProperties`!
"""

from __future__ import annotations

import gc
import json
import math
import pathlib
import sys
import time
from typing import Any


def _run_training_job(job_path: pathlib.Path) -> dict[str, Any]:
    job = json.loads(job_path.read_text(encoding="utf-8"))
    comfy_root = str(job["comfyui_dir"])
    if comfy_root not in sys.path:
        sys.path.insert(0, comfy_root)

    import numpy as np
    import safetensors.torch
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.utils.checkpoint
    from PIL import Image

    import folder_paths
    import comfy.model_management
    import comfy.quant_ops
    import comfy.sd
    import comfy.utils
    import comfy_kitchen.backends.eager as ck_eager

    # Pure differentiable eager RoPE/AdaLN strictly in-memory for this training subprocess
    for fn_name in (
        "rms_rope_split_half",
        "rms_rope",
        "apply_rope_split_half",
        "apply_rope",
        "adaln",
        "rms_adaln",
    ):
        if hasattr(ck_eager, fn_name) and hasattr(comfy.quant_ops.ck, fn_name):
            setattr(comfy.quant_ops.ck, fn_name, getattr(ck_eager, fn_name))

    class _LoRALinearWrapper(nn.Module):
        def __init__(self, base: nn.Module, rank: int, alpha: float, device: torch.device, dtype: torch.dtype):
            super().__init__()
            self.base = base
            in_f = base.weight.shape[1]
            out_f = base.weight.shape[0]
            self.rank = rank
            self.alpha = float(alpha)
            self.scale = self.alpha / float(rank)
            self.lora_down = nn.Linear(in_f, rank, bias=False, device=device, dtype=dtype)
            self.lora_up = nn.Linear(rank, out_f, bias=False, device=device, dtype=dtype)
            nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_up.weight)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            base_out = self.base(x)
            delta = self.lora_up(self.lora_down(x.to(self.lora_down.weight.dtype))) * self.scale
            return base_out + delta.to(base_out.dtype)

    def _attach_anima_dit_lora(dit: nn.Module, rank: int, alpha: float, device: torch.device) -> dict[str, _LoRALinearWrapper]:
        wrappers: dict[str, _LoRALinearWrapper] = {}
        for bi, blk in enumerate(dit.blocks):
            targets = (
                (blk.self_attn, "q_proj", f"lora_unet_blocks_{bi}_self_attn_q_proj"),
                (blk.self_attn, "k_proj", f"lora_unet_blocks_{bi}_self_attn_k_proj"),
                (blk.self_attn, "v_proj", f"lora_unet_blocks_{bi}_self_attn_v_proj"),
                (blk.self_attn, "output_proj", f"lora_unet_blocks_{bi}_self_attn_output_proj"),
                (blk.cross_attn, "q_proj", f"lora_unet_blocks_{bi}_cross_attn_q_proj"),
                (blk.cross_attn, "k_proj", f"lora_unet_blocks_{bi}_cross_attn_k_proj"),
                (blk.cross_attn, "v_proj", f"lora_unet_blocks_{bi}_cross_attn_v_proj"),
                (blk.cross_attn, "output_proj", f"lora_unet_blocks_{bi}_cross_attn_output_proj"),
                (blk.mlp, "layer1", f"lora_unet_blocks_{bi}_mlp_layer1"),
                (blk.mlp, "layer2", f"lora_unet_blocks_{bi}_mlp_layer2"),
            )
            for parent, attr, kohya_key in targets:
                orig = getattr(parent, attr)
                w = _LoRALinearWrapper(orig, rank=rank, alpha=alpha, device=device, dtype=torch.bfloat16)
                setattr(parent, attr, w)
                wrappers[kohya_key] = w
        return wrappers

    def _enable_block_checkpointing(dit: nn.Module) -> None:
        for blk in dit.blocks:
            orig_fwd = blk.forward

            def _make_ckpt(fn):
                def _wrapped(*args, **kwargs):
                    def _call(*inner_args):
                        return fn(*inner_args, **kwargs)
                    return torch.utils.checkpoint.checkpoint(_call, *args, use_reentrant=False)
                return _wrapped

            blk.forward = _make_ckpt(orig_fwd)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    samples: list[dict[str, str]] = list(job["samples"])
    if not samples:
        raise ValueError("No training samples provided to _anima_lora_worker")

    unet_name = str(job["unet_name"])
    clip_name = str(job["clip_name"])
    vae_name = str(job["vae_name"])
    output_path = pathlib.Path(job["output_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rank = int(job.get("rank", 16))
    alpha = float(job.get("alpha", float(rank)))
    steps = int(job.get("steps", 180))
    lr = float(job.get("lr", 5e-4))
    train_res = int(job.get("resolution", 512))
    seed = int(job.get("seed", 42))
    allow_hflip = bool(job.get("allow_hflip", False))

    unet_path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
    clip_path = folder_paths.get_full_path_or_raise("text_encoders", clip_name)
    vae_path = folder_paths.get_full_path_or_raise("vae", vae_name)

    # 1) Encode each training crop individually via 3D-compatible qwen_image_vae -> (1, 16, 1, H/8, W/8)
    vae_sd = comfy.utils.load_torch_file(vae_path)
    vae = comfy.sd.VAE(sd=vae_sd)
    raw_latents: list[torch.Tensor] = []
    captions: list[str] = []
    with torch.no_grad():
        for item in samples:
            img_p = pathlib.Path(item["image_path"])
            cap = str(item["caption"])
            with Image.open(img_p) as im:
                im_rgb = im.convert("RGB").resize((train_res, train_res), Image.Resampling.LANCZOS)
                arr = np.asarray(im_rgb, dtype=np.float32) / 255.0
                lt = vae.encode(torch.from_numpy(arr)[None, ...])
                raw_latents.append(lt.cpu())
                captions.append(cap)
                if allow_hflip:
                    im_fl = im_rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                    arr_fl = np.asarray(im_fl, dtype=np.float32) / 255.0
                    lt_fl = vae.encode(torch.from_numpy(arr_fl)[None, ...])
                    raw_latents.append(lt_fl.cpu())
                    captions.append(cap)
    del vae, vae_sd
    comfy.model_management.soft_empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2) Encode minimal identity-free captions with Qwen3 CLIP
    clip = comfy.sd.load_clip(
        ckpt_paths=[clip_path],
        embedding_directory=folder_paths.get_folder_paths("embeddings"),
        clip_type=comfy.sd.CLIPType.QWEN_IMAGE,
    )
    raw_conds: list[Any] = []
    with torch.no_grad():
        for cap in captions:
            tokens = clip.tokenize(cap)
            raw_conds.append(clip.encode_from_tokens_scheduled(tokens))
    del clip
    comfy.model_management.soft_empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3) Load Anima DiT in bf16 & pre-compute frozen llm_adapter context embeddings ONCE
    mp = comfy.sd.load_diffusion_model(unet_path)
    base_model = mp.model
    dit = base_model.diffusion_model
    dit.to(device=device, dtype=torch.bfloat16)
    dit.requires_grad_(False)
    dit.eval()

    x0_list: list[torch.Tensor] = []
    ctx_list: list[torch.Tensor] = []
    with torch.no_grad():
        for lt, c_sched in zip(raw_latents, raw_conds):
            x0 = base_model.process_latent_in(lt.to(device=device, dtype=torch.bfloat16))
            x0_list.append(x0)
            c_tensor, c_dict = c_sched[0][0], c_sched[0][1]
            c_cross = c_tensor.to(device=device, dtype=torch.bfloat16)
            t5_ids = c_dict.get("t5xxl_ids")
            t5_w = c_dict.get("t5xxl_weights")
            if t5_ids is not None:
                t5_ids = t5_ids.unsqueeze(0).to(device=device)
                if t5_w is not None:
                    t5_w = t5_w.unsqueeze(0).unsqueeze(-1).to(device=device, dtype=torch.bfloat16)
                ctx = dit.preprocess_text_embeds(c_cross, t5_ids, t5xxl_weights=t5_w)
            else:
                ctx = c_cross
            ctx_list.append(ctx.detach())

    print(
        f"[AnimaLoRA] Prepared {len(x0_list)} view sample(s) "
        f"(res={train_res}, hflip={allow_hflip}) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    # 4) Attach 280 official Kohya DiT LoRA layers + block gradient checkpointing
    torch.manual_seed(seed)
    wrappers = _attach_anima_dit_lora(dit, rank=rank, alpha=alpha, device=device)
    _enable_block_checkpointing(dit)
    params = [p for w in wrappers.values() for p in (w.lora_down.weight, w.lora_up.weight)]

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.15)
    gen = torch.Generator(device=device).manual_seed(seed)

    t_tr = time.perf_counter()
    losses: list[float] = []
    n_samples = len(x0_list)
    perm_gen = torch.Generator().manual_seed(seed)
    order: list[int] = []
    for step in range(steps):
        if not order:
            order = torch.randperm(n_samples, generator=perm_gen).tolist()
        idx = order.pop()
        x0 = x0_list[idx]
        ctx = ctx_list[idx]

        eps = torch.randn(x0.shape, generator=gen, device=device, dtype=torch.float32)
        t_val = torch.sigmoid(torch.randn((1,), generator=gen, device=device, dtype=torch.float32) * 0.85).clamp(0.03, 0.97)
        t_b = t_val.view(1, 1, 1, 1, 1)
        x0_f = x0.float()
        xt = (t_b * eps + (1.0 - t_b) * x0_f).to(torch.bfloat16)
        v_target = eps - x0_f
        ts = base_model.model_sampling.timestep(t_val).to(torch.bfloat16)

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v_pred = dit(xt, ts, context=ctx)
            loss = F.mse_loss(v_pred.float(), v_target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss.item()))
        if (step + 1) % 45 == 0 or (step + 1) == steps:
            win = min(30, len(losses))
            avg_l = float(np.mean(losses[-win:]))
            print(f"[AnimaLoRA] step {step + 1:3d}/{steps}: avg_loss={avg_l:.4f} ({time.perf_counter() - t_tr:.1f}s)", flush=True)

    train_sec = time.perf_counter() - t_tr
    loss_start = float(np.mean(losses[: min(20, len(losses))]))
    loss_end = float(np.mean(losses[-min(20, len(losses)) :]))

    # 5) Export exact Kohya Anima LoRA safetensors atomically
    sd: dict[str, torch.Tensor] = {}
    for k, w in wrappers.items():
        sd[f"{k}.lora_down.weight"] = w.lora_down.weight.detach().to(torch.bfloat16).cpu()
        sd[f"{k}.lora_up.weight"] = w.lora_up.weight.detach().to(torch.bfloat16).cpu()
        sd[f"{k}.alpha"] = torch.tensor(float(alpha), dtype=torch.bfloat16)

    tmp_out = output_path.with_suffix(".safetensors.tmp")
    safetensors.torch.save_file(sd, str(tmp_out))
    tmp_out.replace(output_path)

    del dit, base_model, mp, wrappers, opt, x0_list, ctx_list
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "ok": True,
        "output_path": str(output_path),
        "tensors": len(sd),
        "size_mb": round(output_path.stat().st_size / (1024 * 1024), 2),
        "steps": steps,
        "samples": len(captions),
        "train_seconds": round(train_sec, 1),
        "total_seconds": round(time.perf_counter() - t0, 1),
        "loss_start": round(loss_start, 4),
        "loss_end": round(loss_end, 4),
    }


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: _anima_lora_worker.py <job.json>", file=sys.stderr)
        return 2
    job_path = pathlib.Path(sys.argv[1])
    res_path = job_path.with_suffix(".result.json")
    result = _run_training_job(job_path)
    res_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[AnimaLoRA] DONE -> {result['output_path']} ({result['size_mb']} MB, {result['train_seconds']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

