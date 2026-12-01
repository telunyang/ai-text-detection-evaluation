from __future__ import annotations

from typing import Any


def _language(language: str | None, prompt_config: dict[str, Any]) -> str:
    code = str(language or "en").lower().replace("-", "_")
    aliases = dict(prompt_config.get("aliases") or {})
    code = str(aliases.get(code, code))
    languages = prompt_config.get("languages") or {}
    fallback = str(prompt_config.get("fallback_language", "en"))
    return code if code in languages else fallback


def continuation_messages(
    prefix_text: str,
    target_tokens: int,
    language: str | None,
    prompt_config: dict[str, Any],
) -> list[dict[str, str]]:
    code = _language(language, prompt_config)
    prompt = prompt_config["languages"][code]
    return [
        {"role": "system", "content": str(prompt["continuation_system"])},
        {
            "role": "user",
            "content": str(prompt["continuation_user"]).format(
                target_tokens=int(target_tokens), prefix=prefix_text
            ),
        },
    ]


def paraphrase_messages(
    text: str,
    target_tokens: int,
    language: str | None,
    prompt_config: dict[str, Any],
) -> list[dict[str, str]]:
    code = _language(language, prompt_config)
    prompt = prompt_config["languages"][code]
    return [
        {"role": "system", "content": str(prompt["paraphrase_system"])},
        {
            "role": "user",
            "content": str(prompt["paraphrase_user"]).format(
                target_tokens=int(target_tokens), text=text
            ),
        },
    ]
