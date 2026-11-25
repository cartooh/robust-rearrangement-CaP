"""Load a public BC / ResiP checkpoint of the ResiP release for evaluation next to the CaP policies."""
import torch
from omegaconf import OmegaConf


def _orthogonal_with_gpu_fallback():
    """torch.nn.init.orthogonal_ needs LAPACK; on a PyTorch build without the CPU one, do the QR on the GPU."""
    plain = torch.nn.init.orthogonal_

    def orthogonal_(tensor, gain=1):
        try:
            return plain(tensor, gain)
        except RuntimeError:
            if not torch.cuda.is_available():
                raise
            with torch.no_grad():
                tensor.copy_(plain(torch.empty_like(tensor, device="cuda"), gain))
            return tensor
    return plain, orthogonal_


def load_actor(ckpt, inference_steps=4, device="cuda"):
    from src.behavior import get_actor
    ck = torch.load(ckpt, map_location="cpu")
    if "model_state_dict" not in ck and "config" in ck:   # the BC checkpoints of some tasks are one flat state dict + "config"
        ck = dict(model_state_dict={k: v for k, v in ck.items() if k != "config"}, config=ck["config"])
    cfg = OmegaConf.create(ck["config"])
    if "base_policy" in cfg and "action_dim" not in cfg:   # residual checkpoints (same fix as src/eval/evaluate_model.py)
        cfg.action_dim = cfg.base_policy.action_dim
    plain, patched = _orthogonal_with_gpu_fallback()
    torch.nn.init.orthogonal_ = patched
    try:
        actor = get_actor(cfg=cfg, device=torch.device(device))
    finally:
        torch.nn.init.orthogonal_ = plain
    if hasattr(actor, "inference_steps"):
        actor.inference_steps = inference_steps
    actor.load_state_dict(ck["model_state_dict"]); actor.eval(); actor.to(device)
    return actor, cfg
