from fdg_study.conditions import conditions_for_tuning
from fdg_study.config import load_yaml


def test_main_conditions_follow_experiment_yaml():
    experiment = load_yaml("configs/experiment.yaml")["experiment"]
    assert conditions_for_tuning(experiment, "base") == ["base_raw_continuation"]
    assert conditions_for_tuning(experiment, "instruct") == [
        "instruct_prompted_continuation",
        "instruct_paraphrase",
    ]


def test_removed_raw_instruct_condition_is_rejected():
    experiment = load_yaml("configs/experiment.yaml")["experiment"]
    try:
        conditions_for_tuning(
            experiment, "instruct", requested=["instruct_raw_continuation"]
        )
    except ValueError:
        return
    raise AssertionError("Raw-prefix Instruct generation must not be supported by the current workflow")
