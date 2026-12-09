"""config.yaml: the optional YAML source that overlays the env-based Settings."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from vicp.core.config import Settings, YamlConfig, apply_yaml_config, load_yaml_config
from vicp.server.__main__ import main as cli_main

FULL = """\
server:
  host: 0.0.0.0
  port: 9123
  allowed_hosts: [localhost, vicp.local]
paths:
  data_dir: /tmp/vicp-yaml-data
  ffmpeg: /usr/bin/ffmpeg
  ffprobe: /usr/bin/ffprobe
models:
  stt_model: medium
  tts_model: tts_models/es/css10/vits
  device: cpu
llm:
  provider: openai
  model: gpt-4o-mini
  base_url: http://localhost:1234/v1
budget:
  mode: cap
  total_usd: 25
  reserve_ratio: 0.2
  approval_threshold_usd: 2.5
checkpoint:
  policy: always
  dir: /tmp/vicp-yaml-checkpoints
"""


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def _cfg(tmp_path: Path, text: str) -> YamlConfig:
    return YamlConfig.model_validate(load_yaml_config(_write(tmp_path, text)))


def test_yaml_config_validates_every_section(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, FULL)
    assert (cfg.server.host, cfg.server.port) == ("0.0.0.0", 9123)
    assert cfg.server.allowed_hosts == ["localhost", "vicp.local"]
    assert cfg.paths.data_dir == Path("/tmp/vicp-yaml-data")
    assert (cfg.paths.ffmpeg, cfg.paths.ffprobe) == ("/usr/bin/ffmpeg", "/usr/bin/ffprobe")
    assert (cfg.models.stt_model, cfg.models.tts_model, cfg.models.device) == (
        "medium",
        "tts_models/es/css10/vits",
        "cpu",
    )
    assert (cfg.llm.provider, cfg.llm.model) == ("openai", "gpt-4o-mini")
    assert cfg.llm.base_url == "http://localhost:1234/v1"
    assert (cfg.budget.mode, cfg.budget.total_usd) == ("cap", 25)
    assert (cfg.budget.reserve_ratio, cfg.budget.approval_threshold_usd) == (0.2, 2.5)
    assert (cfg.checkpoint.policy, cfg.checkpoint.dir) == ("always", Path("/tmp/vicp-yaml-checkpoints"))


def test_yaml_config_applies_every_section_to_settings(tmp_path: Path) -> None:
    applied = apply_yaml_config(Settings(data_dir=tmp_path / "env"), _cfg(tmp_path, FULL))
    assert (applied.host, applied.port) == ("0.0.0.0", 9123)
    assert applied.allowed_hosts == ["localhost", "vicp.local"]
    assert applied.data_dir == Path("/tmp/vicp-yaml-data")
    assert (applied.ffmpeg, applied.ffprobe) == ("/usr/bin/ffmpeg", "/usr/bin/ffprobe")
    assert (applied.stt_model, applied.tts_model, applied.device) == ("medium", "tts_models/es/css10/vits", "cpu")
    assert (applied.llm_provider, applied.llm_model) == ("openai", "gpt-4o-mini")
    assert applied.llm_base_url == "http://localhost:1234/v1"
    assert (applied.budget_mode, applied.budget_total_usd) == ("cap", 25)
    assert (applied.budget_reserve_ratio, applied.budget_approval_threshold_usd) == (0.2, 2.5)
    assert (applied.checkpoint_policy, applied.checkpoint_dir) == ("always", Path("/tmp/vicp-yaml-checkpoints"))


def test_yaml_overrides_env_defaults_only_for_fields_it_sets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VICP_HOST", "10.0.0.1")
    monkeypatch.setenv("VICP_PORT", "1111")
    applied = apply_yaml_config(Settings(), _cfg(tmp_path, "server:\n  port: 9123\n"))
    assert applied.port == 9123  # the YAML value wins over the environment
    assert applied.host == "10.0.0.1"  # a field the file does not set keeps its env value


def test_explicit_null_keeps_the_environment_value(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VICP_PORT", "1111")
    applied = apply_yaml_config(Settings(), _cfg(tmp_path, "server:\n  port: null\n"))
    assert applied.port == 1111


def test_empty_or_missing_sections_change_nothing(tmp_path: Path) -> None:
    base = Settings(data_dir=tmp_path / "data")
    assert apply_yaml_config(base, YamlConfig()) == base
    assert apply_yaml_config(base, _cfg(tmp_path, "")) == base
    assert apply_yaml_config(base, _cfg(tmp_path, "server: {}\n")) == base


def test_unknown_section_lists_the_allowed_ones(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"unknown section\(s\) output; allowed sections: budget, checkpoint, llm"):
        load_yaml_config(_write(tmp_path, "output:\n  dir: /tmp\n"))


def test_unknown_field_in_a_section_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        load_yaml_config(_write(tmp_path, "server:\n  bind: 0.0.0.0\n"))


@pytest.mark.parametrize(
    "document",
    [
        "token: abc\n",
        "llm:\n  api_key: sk-123\n",
        "server:\n  allowed_hosts: [localhost]\n  password: hunter2\n",
        "checkpoint:\n  meta: [{client_secret: x}]\n",
    ],
)
def test_secret_keys_are_rejected_anywhere(tmp_path: Path, document: str) -> None:
    with pytest.raises(ValueError, match="environment-only"):
        load_yaml_config(_write(tmp_path, document))


def test_malformed_yaml_is_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="malformed YAML"):
        load_yaml_config(_write(tmp_path, "server: [unclosed\n"))


def test_non_mapping_document_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="mapping"):
        load_yaml_config(_write(tmp_path, "- a\n- b\n"))


def test_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_yaml_config(tmp_path / "nope.yaml")


@pytest.mark.parametrize(
    "document",
    ["server:\n  port: 70000\n", "budget:\n  reserve_ratio: 1.5\n", "models:\n  device: quantum\n"],
)
def test_section_values_are_validated(tmp_path: Path, document: str) -> None:
    with pytest.raises(ValidationError):
        load_yaml_config(_write(tmp_path, document))


def test_serve_config_flag_applies_the_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VICP_DATA_DIR", str(tmp_path / "data"))
    served: dict[str, Any] = {}
    monkeypatch.setattr("uvicorn.run", lambda app, host, port, log_level: served.update(host=host, port=port))
    path = _write(tmp_path, "server:\n  port: 9126\n")
    cli_main(["serve", "--config", str(path)])
    assert served == {"host": "127.0.0.1", "port": 9126}
    # An explicit flag wins over the file.
    cli_main(["serve", "--config", str(path), "--port", "9127"])
    assert served == {"host": "127.0.0.1", "port": 9127}


def test_serve_config_flag_rejects_a_bad_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("VICP_DATA_DIR", str(tmp_path / "data"))
    for path, message in (
        (_write(tmp_path, "token: abc\n"), "environment-only"),
        (tmp_path / "missing.yaml", "missing.yaml"),
    ):
        with pytest.raises(SystemExit) as stop:
            cli_main(["serve", "--config", str(path)])
        assert stop.value.code == 2
        assert message in capsys.readouterr().err
