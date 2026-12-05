from __future__ import annotations

from pathlib import Path

import pytest

from evaluacion_rag.config import (
    IndexConfig,
    ModelConfig,
    PromptName,
    SweepConfig,
    load_config,
)


def test_default_sweep_expands_to_one_run() -> None:
    sweep = SweepConfig()

    runs = sweep.expand()

    assert len(runs) == 1
    assert runs[0].top_k == 4
    assert runs[0].prompt is PromptName.ESTRICTO
    assert runs[0].id.startswith("c900-o150__ollama-llama3-1-8b__k4__estricto")


def test_expand_builds_the_cartesian_product() -> None:
    sweep = SweepConfig(
        indexes=[IndexConfig(chunk_size=500, chunk_overlap=80), IndexConfig()],
        models=[
            ModelConfig(model="llama3.1:8b"),
            ModelConfig(model="qwen3.5:9b"),
        ],
        top_k=[2, 4],
        prompts=[PromptName.ESTRICTO, PromptName.CONCISO],
        repetitions=2,
    )

    runs = sweep.expand()

    assert len(runs) == 2 * 2 * 2 * 2 * 2
    assert len({run.id for run in runs}) == len(runs)
    assert {run.top_k for run in runs} == {2, 4}


def test_model_id_is_safe_for_paths() -> None:
    model = ModelConfig(provider="openrouter", model="openai/gpt-4o-mini")

    assert model.id == "openrouter-openai-gpt-4o-mini"


def test_index_key_shares_embeddings_across_chat_models() -> None:
    sweep = SweepConfig(
        models=[
            ModelConfig(model="llama3.1:8b"),
            ModelConfig(model="qwen3.5:9b"),
        ]
    )

    keys = {run.index_key for run in sweep.expand()}

    assert len(keys) == 1


def test_overlap_must_be_smaller_than_chunk_size() -> None:
    with pytest.raises(ValueError, match="chunk_overlap"):
        IndexConfig(chunk_size=300, chunk_overlap=300)


def test_unknown_prompt_is_rejected() -> None:
    with pytest.raises(ValueError):
        SweepConfig(prompts=["inventado"])  # type: ignore[list-item]


def test_empty_sections_are_rejected() -> None:
    with pytest.raises(ValueError, match="indexes"):
        SweepConfig(indexes=[])
    with pytest.raises(ValueError, match="models"):
        SweepConfig(models=[])
    with pytest.raises(ValueError, match="top_k"):
        SweepConfig(top_k=[])


def test_load_config_reads_yaml(tmp_path: Path) -> None:
    path = tmp_path / "sweep.yaml"
    path.write_text(
        """
docs: data/raw
dataset: data/eval/golden.jsonl
indexes:
  - chunk_size: 600
    chunk_overlap: 100
models:
  - provider: ollama
    model: llama3.1:8b
top_k: [2, 4]
prompts: [estricto]
judge: true
max_cases: 3
""",
        encoding="utf-8",
    )

    sweep = load_config(path)

    assert sweep.judge is True
    assert sweep.max_cases == 3
    assert len(sweep.expand()) == 2


def test_load_config_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "no-existe.yaml")


def test_load_config_rejects_non_mapping(tmp_path: Path) -> None:
    path = tmp_path / "sweep.yaml"
    path.write_text("- uno\n- dos\n", encoding="utf-8")

    with pytest.raises(ValueError, match="objeto YAML"):
        load_config(path)
