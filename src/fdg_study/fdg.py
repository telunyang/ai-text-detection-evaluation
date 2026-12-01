from __future__ import annotations

from typing import Any
import math


def _score_shifted(logits, labels, mask):
    import torch

    labels = labels.to(logits.device)
    mask = mask.to(logits.device, dtype=torch.float32)
    lprobs = torch.log_softmax(logits.float(), dim=-1)
    probs = lprobs.exp()
    observed = lprobs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    reference = (probs * lprobs).sum(dim=-1)
    second = (probs * lprobs.square()).sum(dim=-1)
    variance = (second - reference.square()).clamp_min(1e-12)

    valid = mask.sum().clamp_min(1.0)
    observed_sum = (observed * mask).sum()
    reference_sum = (reference * mask).sum()
    variance_sum = (variance * mask).sum()
    discrepancy = (observed_sum - reference_sum) / variance_sum.sqrt().clamp_min(1e-12)

    def masked_mean(values):
        return ((values * mask).sum() / valid).item()

    def masked_std(values):
        mean = (values * mask).sum() / valid
        var = (((values - mean).square() * mask).sum() / valid).clamp_min(0)
        return var.sqrt().item()

    entropy = -reference
    entropy_max = entropy.masked_fill(mask == 0, float("-inf")).max().item()
    entropy_min = entropy.masked_fill(mask == 0, float("inf")).min().item()
    contributions = ((observed - reference) * mask).detach().cpu()
    denom = variance_sum.sqrt().clamp_min(1e-12).item()

    return {
        "fdg_discrepancy": discrepancy.item(),
        "fdg_raw_gap": (observed_sum - reference_sum).item(),
        "fdg_denom": denom,
        "token_count_used": int(mask.sum().item()),
        "ll_mean": masked_mean(observed),
        "ll_std": masked_std(observed),
        "ref_mean": masked_mean(reference),
        "ref_std": masked_std(reference),
        "var_mean": masked_mean(variance),
        "var_std": masked_std(variance),
        "entropy_max": entropy_max,
        "entropy_min": entropy_min,
        "token_contributions": contributions[0].tolist(),
    }


def score_token_ids(loaded, input_ids: list[int], target_start: int = 1, max_length: int = 850) -> dict[str, Any] | None:
    import torch

    ids = input_ids[:max_length]
    if len(ids) < 2 or target_start >= len(ids):
        return None
    tensor = torch.tensor([ids], dtype=torch.long, device=loaded.input_device)
    attention = torch.ones_like(tensor)
    with torch.inference_mode():
        outputs = loaded.model(input_ids=tensor, attention_mask=attention, use_cache=False)
    logits = outputs.logits[:, :-1, :]
    labels = tensor[:, 1:]
    mask = torch.zeros_like(labels, dtype=torch.float32)
    first_label_index = max(0, target_start - 1)
    mask[:, first_label_index:] = 1.0
    result = _score_shifted(logits, labels, mask)
    del outputs, logits
    return result


def score_plain_text(loaded, text: str, max_length: int = 850) -> dict[str, Any] | None:
    ids = loaded.tokenizer.encode(str(text), add_special_tokens=True)
    return score_token_ids(loaded, ids, target_start=1, max_length=max_length)


def score_target_with_context(
    loaded,
    context_ids: list[int],
    target_ids: list[int],
    max_length: int = 850,
) -> dict[str, Any] | None:
    if not context_ids or not target_ids:
        return None
    available = max_length - len(context_ids)
    if available <= 0:
        context_ids = context_ids[-max(1, max_length // 2) :]
        available = max_length - len(context_ids)
    target_ids = target_ids[:available]
    combined = context_ids + target_ids
    return score_token_ids(loaded, combined, target_start=len(context_ids), max_length=max_length)
