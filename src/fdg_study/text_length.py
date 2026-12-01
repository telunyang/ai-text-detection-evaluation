from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class TokenLengthController:
    tokenizer: Any
    name: str

    def encode(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(str(text), add_special_tokens=False))

    def count(self, text: str) -> int:
        return len(self.encode(text))

    def decode(self, ids: list[int]) -> str:
        return str(self.tokenizer.decode(ids, skip_special_tokens=True)).strip()

    def split(self, text: str, prefix_tokens: int) -> tuple[str, str, int, int]:
        ids = self.encode(text)
        prefix_ids = ids[: max(0, int(prefix_tokens))]
        suffix_ids = ids[max(0, int(prefix_tokens)) :]
        return self.decode(prefix_ids), self.decode(suffix_ids), len(ids), len(suffix_ids)

    def truncate(self, text: str, target_tokens: int) -> tuple[str, int, int]:
        ids = self.encode(text)
        raw_count = len(ids)
        selected = ids[: max(0, int(target_tokens))]
        return self.decode(selected), len(selected), raw_count


def load_length_controller(config: dict[str, Any]) -> TokenLengthController:
    from transformers import AutoTokenizer

    model_name = str(config.get("reference_tokenizer") or config.get("tokenizer_model") or "google/gemma-4-31B-it")
    kwargs: dict[str, Any] = {
        "use_fast": bool(config.get("use_fast", True)),
        "trust_remote_code": bool(config.get("trust_remote_code", True)),
        "local_files_only": bool(config.get("local_files_only", False)),
    }
    if config.get("revision") is not None:
        kwargs["revision"] = config["revision"]
    tokenizer = AutoTokenizer.from_pretrained(model_name, **kwargs)
    return TokenLengthController(tokenizer=tokenizer, name=model_name)
