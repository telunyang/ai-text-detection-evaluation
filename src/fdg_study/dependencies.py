from __future__ import annotations

from dataclasses import dataclass
from importlib import metadata
from importlib.util import find_spec
import os
import subprocess
import sys
from typing import Iterable

from packaging.requirements import Requirement
from packaging.version import InvalidVersion, Version


@dataclass(frozen=True)
class RuntimeDependency:
    module: str
    requirement: str
    scopes: frozenset[str]
    purpose: str


@dataclass(frozen=True)
class DependencyIssue:
    module: str
    requirement: str
    installed_version: str | None
    purpose: str
    reason: str


DEPENDENCIES: tuple[RuntimeDependency, ...] = (
    RuntimeDependency("yaml", "PyYAML>=6.0", frozenset({"core"}), "YAML configuration"),
    RuntimeDependency("numpy", "numpy>=1.26", frozenset({"core"}), "numerical arrays"),
    RuntimeDependency("packaging", "packaging>=24.2", frozenset({"core"}), "dependency compatibility checks"),
    RuntimeDependency("pandas", "pandas>=2.2", frozenset({"core"}), "tabular artifacts"),
    RuntimeDependency("pyarrow", "pyarrow>=17.0", frozenset({"core", "data"}), "Parquet input/output"),
    RuntimeDependency("tqdm", "tqdm>=4.66", frozenset({"core"}), "progress reporting"),
    RuntimeDependency("filelock", "filelock>=3.12", frozenset({"core"}), "cache locking"),
    RuntimeDependency("psutil", "psutil>=6.0", frozenset({"core"}), "resource telemetry"),
    RuntimeDependency("requests", "requests>=2.32", frozenset({"data"}), "HPLT HTTPS streaming"),
    RuntimeDependency("zstandard", "zstandard>=0.23", frozenset({"data"}), "HPLT .jsonl.zst decompression"),
    RuntimeDependency("datasets", "datasets>=3.0.0", frozenset({"data", "local"}), "Hugging Face datasets"),
    RuntimeDependency("huggingface_hub", "huggingface_hub>=1.24.0", frozenset({"data", "local"}), "Hub downloads and cache"),
    RuntimeDependency("hf_xet", "hf-xet>=1.5.2", frozenset({"local"}), "Xet transfer engine for very large Hub repositories"),
    RuntimeDependency("torch", "torch>=2.5", frozenset({"local"}), "local model execution"),
    # This exact pair is deliberate. Transformers 5.10.x eagerly constructed
    # unversioned Hub kernel repositories, while kernels >=0.15 rejects them.
    RuntimeDependency("transformers", "transformers==5.14.1", frozenset({"local"}), "model and tokenizer loading"),
    RuntimeDependency("kernels", "kernels==0.15.2", frozenset({"local"}), "native and Hub kernel support, including gpt-oss MXFP4"),
    RuntimeDependency("accelerate", "accelerate>=1.1.0", frozenset({"local"}), "device placement"),
    RuntimeDependency("sklearn", "scikit-learn>=1.5", frozenset({"local"}), "evaluation metrics"),
    RuntimeDependency("scipy", "scipy>=1.13", frozenset({"local"}), "statistical analysis"),
)


def dependency_available(module: str) -> bool:
    try:
        return find_spec(module) is not None
    except (ImportError, ModuleNotFoundError, AttributeError, ValueError):
        return False


def dependencies_for_scopes(scopes: Iterable[str]) -> list[RuntimeDependency]:
    selected = set(scopes)
    if not selected:
        selected = {"core", "data", "local"}
    return [dependency for dependency in DEPENDENCIES if dependency.scopes & selected]


def missing_dependencies(scopes: Iterable[str]) -> list[RuntimeDependency]:
    return [
        dependency
        for dependency in dependencies_for_scopes(scopes)
        if not dependency_available(dependency.module)
    ]


def installed_distribution_version(dependency: RuntimeDependency) -> str | None:
    """Return the installed distribution version for a runtime dependency."""

    distribution = Requirement(dependency.requirement).name
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def incompatible_dependencies(scopes: Iterable[str]) -> list[DependencyIssue]:
    """Return installed dependencies whose versions violate project constraints."""

    issues: list[DependencyIssue] = []
    for dependency in dependencies_for_scopes(scopes):
        if not dependency_available(dependency.module):
            continue
        requirement = Requirement(dependency.requirement)
        installed = installed_distribution_version(dependency)
        if installed is None:
            issues.append(
                DependencyIssue(
                    module=dependency.module,
                    requirement=dependency.requirement,
                    installed_version=None,
                    purpose=dependency.purpose,
                    reason="distribution metadata is unavailable",
                )
            )
            continue
        try:
            compatible = requirement.specifier.contains(Version(installed), prereleases=True)
        except InvalidVersion:
            compatible = False
        if not compatible:
            issues.append(
                DependencyIssue(
                    module=dependency.module,
                    requirement=dependency.requirement,
                    installed_version=installed,
                    purpose=dependency.purpose,
                    reason="installed version does not satisfy the project requirement",
                )
            )
    return issues


def local_stack_smoke_test(timeout_seconds: float = 90.0) -> dict[str, object]:
    """Import the exact path used by Qwen local generation in a clean process.

    A subprocess is intentional: failed lazy imports can leave ``transformers``
    partially initialized in ``sys.modules``.  The smoke test catches that class
    of failure before a long experiment stage begins.
    """

    code = "\n".join(
        [
            "from transformers import AutoModelForCausalLM, AutoTokenizer",
            "from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM",
            "print('transformers-local-stack-ok')",
        ]
    )
    environment = os.environ.copy()
    environment.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            env=environment,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "ok": False,
            "return_code": None,
            "stdout": exc.stdout or "",
            "stderr": exc.stderr or "",
            "error": f"local Transformers import smoke test timed out after {timeout_seconds:.0f}s",
        }
    return {
        "ok": result.returncode == 0,
        "return_code": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "error": None if result.returncode == 0 else "local Transformers import smoke test failed",
    }


def local_stack_repair_command() -> str:
    return (
        f"{sys.executable} -m pip install --upgrade --force-reinstall "
        '"transformers==5.14.1" "kernels==0.15.2"'
    )
