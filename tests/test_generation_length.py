from types import SimpleNamespace

import pytest
torch = pytest.importorskip("torch")

from fdg_study.generation import GenerationLengthError, _generate_visible_with_retries
from fdg_study.text_length import TokenLengthController


class SpaceTokenizer:
    pad_token_id = 0
    eos_token_id = 9999
    model_max_length = 4096

    def encode(self, text, add_special_tokens=False):
        values = []
        for token in str(text).strip().split():
            if token.startswith("t") and token[1:].isdigit():
                values.append(int(token[1:]))
            else:
                values.append(abs(hash(token)) % 1000 + 1)
        return values

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(f"t{int(value)}" for value in ids if not (skip_special_tokens and int(value) == self.eos_token_id))

    def __call__(self, text, return_tensors="pt", add_special_tokens=True):
        ids = self.encode(text, add_special_tokens=False)
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}


class SequenceModel:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = 0
        self.config = SimpleNamespace(max_position_embeddings=4096)

    def generate(self, **kwargs):
        output = self.outputs[min(self.calls, len(self.outputs) - 1)]
        self.calls += 1
        addition = torch.tensor([output], dtype=kwargs["input_ids"].dtype, device=kwargs["input_ids"].device)
        return torch.cat([kwargs["input_ids"], addition], dim=1)


def _loaded(outputs):
    tokenizer = SpaceTokenizer()
    return SimpleNamespace(
        tokenizer=tokenizer,
        model=SequenceModel(outputs),
        hf_name="example/model",
    )


def _policy(**updates):
    base = {
        "max_attempts": 3,
        "retry_on_short": True,
        "seed_stride": 100,
        "request_growth_factor": 1.25,
        "enforce_min_new_tokens": True,
        "min_new_tokens_buffer": 1,
        "max_new_tokens_ceiling": 64,
        "on_shortfall": "error",
    }
    base.update(updates)
    return base




def _sanitization_policy():
    return {
        "enabled": True,
        "store_raw_output": False,
        "store_removed_content": False,
        "on_residual_leak": "error",
        "require_nonempty_output": True,
        "migrate_legacy_clean_rows": True,
        "harmony_families": ["gpt-oss"],
        "extract_final_channels": ["final"],
        "extract_final_tagged_blocks": ["final", "answer", "response"],
        "drop_harmony_channels": ["analysis", "commentary"],
        "strip_tagged_blocks": ["think", "thinking", "analysis", "reasoning", "scratchpad"],
        "strip_labeled_reasoning_preamble": True,
        "strip_control_tokens": True,
        "prohibited_markers": ["<think", "<|channel|>analysis"],
    }

def test_local_length_retry_is_bounded_and_succeeds():
    loaded = _loaded([[11, 12], [21, 22, 23, 24, 25]])
    context = {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.tensor([[1, 1]])}
    result = _generate_visible_with_retries(
        loaded=loaded,
        context=context,
        decoding={"do_sample": False, "use_cache": True},
        target_length=4,
        base_max_new_tokens=5,
        seed=7,
        policy=_policy(),
        family="example",
        sanitization_policy=_sanitization_policy(),
    )
    assert result["successful_attempt"] == 2
    assert len(result["attempts"]) == 2
    assert len(result["visible_ids"]) == 5
    assert result["attempts"][0]["enough_tokens"] is False
    assert result["attempts"][1]["enough_tokens"] is True


def test_local_length_retry_reports_shortfall_after_limit():
    loaded = _loaded([[11], [12], [13]])
    context = {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.tensor([[1, 1]])}
    with pytest.raises(GenerationLengthError) as info:
        _generate_visible_with_retries(
            loaded=loaded,
            context=context,
            decoding={"do_sample": False, "use_cache": True},
            target_length=4,
            base_max_new_tokens=5,
            seed=7,
            policy=_policy(max_attempts=2),
            family="example",
            sanitization_policy=_sanitization_policy(),
        )
    assert info.value.details["generation_attempts"] == 2
    assert info.value.details["length_match_status"] == "short_after_retries"


def test_reference_controller_splits_and_truncates_visible_text():
    controller = TokenLengthController(SpaceTokenizer(), "space-tokenizer")
    prefix, suffix, source_count, suffix_count = controller.split("t1 t2 t3 t4 t5", 2)
    assert prefix == "t1 t2"
    assert suffix == "t3 t4 t5"
    assert source_count == 5
    assert suffix_count == 3
    truncated, selected, raw = controller.truncate("t9 t8 t7 t6", 3)
    assert truncated == "t9 t8 t7"
    assert selected == 3
    assert raw == 4
