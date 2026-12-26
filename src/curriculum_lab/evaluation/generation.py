"""Text generation for qualitative samples."""
from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn.functional as F


@torch.no_grad()
def generate(
    model: torch.nn.Module,
    prompt_ids: Sequence[int],
    max_new_tokens: int = 80,
    temperature: float = 0.8,
    top_k: Optional[int] = 50,
    eos_id: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
) -> list:
    """Autoregressive sampling for a single prompt. Returns prompt + new token IDs."""
    device = next(model.parameters()).device
    ctx = model.config.context_length
    ids = torch.tensor(list(prompt_ids), dtype=torch.long, device=device).view(1, -1)
    was_training = model.training
    model.eval()
    try:
        for _ in range(int(max_new_tokens)):
            cond = ids[:, -ctx:]
            logits, _ = model(cond)
            next_logits = logits[:, -1, :].float()
            if temperature is None or temperature <= 0:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                next_logits = next_logits / float(temperature)
                if top_k is not None and top_k > 0:
                    k = min(int(top_k), next_logits.size(-1))
                    kth = torch.topk(next_logits, k, dim=-1).values[:, -1].unsqueeze(-1)
                    next_logits = next_logits.masked_fill(next_logits < kth, float("-inf"))
                probs = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1, generator=generator)
            ids = torch.cat([ids, next_token], dim=1)
            if eos_id is not None and int(next_token.item()) == int(eos_id):
                break
    finally:
        if was_training:
            model.train()
    return ids[0].tolist()
