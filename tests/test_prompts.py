from fdg_study.config import load_yaml
from fdg_study.prompts import continuation_messages, paraphrase_messages


def test_prompts_are_localized():
    config = load_yaml("configs/prompts.yaml")
    zh = continuation_messages("開頭", 100, "zh_tw", config)
    ja = paraphrase_messages("本文", 100, "ja", config)
    ko = continuation_messages("시작", 100, "ko", config)
    assert "續寫" in zh[0]["content"]
    assert "書き換" in ja[0]["content"]
    assert "이어쓰기" in ko[0]["content"]
