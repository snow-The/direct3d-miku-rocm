"""flash_attn.flash_attn_interface — single function, [B, L, H, D] -> [B, L, H, D] output tensor."""
import torch
import torch.nn.functional as F


def flash_attn_func(q, k, v, *args, **kwargs):
    qa, ka, va = (t.permute(0, 2, 1, 3) for t in (q, k, v))
    out = F.scaled_dot_product_attention(qa, ka, va, dropout_p=0.0, is_causal=False)
    return out.permute(0, 2, 1, 3)
