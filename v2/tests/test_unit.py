"""Unit tests — fast, no external dependencies, no HTTP calls.

Tests the internal components of cursorpipe v2:
  - Settings / config parsing
  - _flatten_messages() message conversion
  - CompletionResult / StreamChunk dataclasses
  - SessionEntry and SessionStore logic
  - Pydantic schema validation
  - Error handler response shapes
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError


# =========================================================================
# Config / Settings
# =========================================================================


@pytest.mark.unit
class TestConfig:
    def test_defaults(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("CURSORPIPE_HOST", raising=False)
        monkeypatch.delenv("CURSORPIPE_PORT", raising=False)
        monkeypatch.delenv("CURSORPIPE_EXPOSE_THINKING", raising=False)
        monkeypatch.delenv("CURSORPIPE_THINKING_LEVEL", raising=False)
        monkeypatch.delenv("CURSORPIPE_LOG_LEVEL", raising=False)
        monkeypatch.delenv("CURSOR_API_KEY", raising=False)

        from cursorpipe._config import Settings

        s = Settings(_env_file=None)
        assert s.host == "0.0.0.0"
        assert s.port == 8080
        assert s.thinking_level == "off"
        assert s.thinking_param is None
        assert s.log_level == "info"
        assert s.bearer_token == ""
        assert s.model == "composer-2.5"

    def test_cors_origins_wildcard(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CURSORPIPE_CORS_ORIGINS", "*")
        from cursorpipe._config import Settings

        s = Settings(_env_file=None)
        assert s.cors_origins_list() == ["*"]

    def test_cors_origins_comma_list(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(
            "CURSORPIPE_CORS_ORIGINS", "http://localhost:3000,http://app.example.com"
        )
        from cursorpipe._config import Settings

        s = Settings(_env_file=None)
        result = s.cors_origins_list()
        assert "http://localhost:3000" in result
        assert "http://app.example.com" in result
        assert len(result) == 2

    def test_cors_origins_single(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CURSORPIPE_CORS_ORIGINS", "https://myapp.com")
        from cursorpipe._config import Settings

        s = Settings(_env_file=None)
        assert s.cors_origins_list() == ["https://myapp.com"]

    def test_env_var_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CURSORPIPE_PORT", "9090")
        monkeypatch.setenv("CURSORPIPE_MODEL", "gpt-5.4-mini")
        from cursorpipe._config import Settings

        s = Settings(_env_file=None)
        assert s.port == 9090
        assert s.model == "gpt-5.4-mini"

    def test_cursor_api_key_alias(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CURSOR_API_KEY", "crsr_test123")
        from cursorpipe._config import Settings

        s = Settings(_env_file=None)
        assert s.cursor_api_key == "crsr_test123"

    def test_local_agent_options_includes_project_setting_sources(self) -> None:
        from cursorpipe._config import local_agent_options, settings

        opts = local_agent_options()
        assert opts.cwd == settings.workspace
        assert list(opts.setting_sources or ()) == ["project"]


@pytest.mark.unit
class TestRequestHeaderLogging:
    def test_effective_log_request_headers_follows_log_level(self) -> None:
        from cursorpipe._config import Settings

        info = Settings(_env_file=None, log_level="info", log_request_headers=None)
        assert info.effective_log_request_headers is False
        debug = Settings(_env_file=None, log_level="debug", log_request_headers=None)
        assert debug.effective_log_request_headers is True

    def test_log_request_headers_override(self) -> None:
        from cursorpipe._config import Settings

        forced = Settings(
            _env_file=None, log_level="info", log_request_headers=True
        )
        assert forced.effective_log_request_headers is True
        off = Settings(
            _env_file=None, log_level="debug", log_request_headers=False
        )
        assert off.effective_log_request_headers is False

    def test_redact_authorization(self) -> None:
        from cursorpipe._request_log import _redact_header_value

        assert _redact_header_value("Authorization", "Bearer secret") == "<redacted>"


@pytest.mark.unit
class TestUserWorkspace:
    def test_subdir_mode_uses_sanitized_user_cwd(self, monkeypatch, tmp_path) -> None:
        from cursorpipe import _config as cfg
        from cursorpipe._config import Settings, local_agent_options_for_session

        monkeypatch.setenv("CURSORPIPE_WORKSPACE", str(tmp_path))
        monkeypatch.setenv("CURSORPIPE_USER_WORKSPACE_MODE", "subdir")
        monkeypatch.setenv("CURSORPIPE_SESSION_USER_ID_ENV", "false")
        monkeypatch.setattr(cfg, "settings", Settings(_env_file=None))

        wire = local_agent_options_for_session(
            "sess-1", user_id_value="user@example.com"
        )
        assert isinstance(wire, dict)
        assert wire["cwd"] == [str(tmp_path / ".cursorpipe/users/user_example.com")]
        assert wire["dirs"] == [str(tmp_path)]

    def test_webchat_agent_key_selects_agent_workspace(
        self, monkeypatch, tmp_path
    ) -> None:
        from cursorpipe import _config as cfg
        from cursorpipe._config import Settings, local_agent_options_for_session
        from cursorpipe._user_workspace import openclaw_agent_id_from_session

        monkeypatch.setenv("CURSORPIPE_WORKSPACE", str(tmp_path))
        monkeypatch.setenv("CURSORPIPE_USER_WORKSPACE_MODE", "off")
        monkeypatch.setenv("CURSORPIPE_SESSION_USER_ID_ENV", "false")
        monkeypatch.setattr(cfg, "settings", Settings(_env_file=None))
        (tmp_path / "openclaw.json").write_text(
            json.dumps(
                {
                    "agents": {
                        "defaults": {"workspace": "workspace"},
                        "entries": {
                            "coordinator": {
                                "workspace": "workspace/coordinator"
                            },
                            "my-research": {
                                "workspace": "workspaces/my-research"
                            },
                        },
                    }
                }
            ),
            encoding="utf-8",
        )

        digest = "44a4bd23fb43e866c2dd3fa45399424f"
        assert openclaw_agent_id_from_session(f"openclaw-webchat-{digest}") is None
        assert openclaw_agent_id_from_session(
            f"openclaw-webchat-../x-{digest}"
        ) is None

        main = local_agent_options_for_session(
            f"openclaw-webchat-main-{digest}"
        )
        assert isinstance(main, dict)
        assert main["cwd"] == [str(tmp_path / "workspace")]
        assert "dirs" not in main or not main["dirs"]

        other = local_agent_options_for_session(
            f"openclaw-webchat-my-research-{digest[:8]}"
        )
        assert isinstance(other, dict)
        assert other["cwd"] == [str(tmp_path / "workspaces" / "my-research")]

        plain = local_agent_options_for_session(f"openclaw-webchat-{digest}")
        assert isinstance(plain, dict)
        assert plain["cwd"] == [str(tmp_path)]

        openwebui = (
            "agent:main:openresponses-user:openwebui:"
            "fc53337d-4ff7-430a-bdc4-55ceb56ce2c0:chat:"
            "14c1908b-0e02-452b-b5f6-296fc1c2eae9:0"
        )
        assert openclaw_agent_id_from_session(openwebui) == "main"
        routed = local_agent_options_for_session(openwebui[:64])
        assert isinstance(routed, dict)
        assert routed["cwd"] == [str(tmp_path / "workspace")]

        other_http = local_agent_options_for_session(
            "agent:my-research:openai-user:openwebui:user:chat:room:1"
        )
        assert isinstance(other_http, dict)
        assert other_http["cwd"] == [str(tmp_path / "workspaces" / "my-research")]

        coordinator = local_agent_options_for_session(
            f"openclaw-webchat-coordinator-{digest[:8]}"
        )
        assert isinstance(coordinator, dict)
        assert coordinator["cwd"] == [str(tmp_path / "workspace" / "coordinator")]

        unlisted = local_agent_options_for_session(
            "agent:writer:openai-user:openwebui:user:chat:room:1"
        )
        assert isinstance(unlisted, dict)
        assert unlisted["cwd"] == [str(tmp_path / "workspace")]

        assert openclaw_agent_id_from_session("agent:../x:rest") is None
        assert openclaw_agent_id_from_session(
            "6be3b645-0ca5-4428-baba-cd79ebb3608f:0"
        ) is None

    def test_transcript_uuid_looks_up_agent_workspace(
        self, monkeypatch, tmp_path
    ) -> None:
        import sqlite3

        from cursorpipe import _config as cfg
        from cursorpipe._config import Settings, local_agent_options_for_session
        from cursorpipe._user_workspace import openclaw_agent_id_from_transcript

        monkeypatch.setenv("CURSORPIPE_WORKSPACE", str(tmp_path))
        monkeypatch.setenv("CURSORPIPE_USER_WORKSPACE_MODE", "off")
        monkeypatch.setenv("CURSORPIPE_SESSION_USER_ID_ENV", "false")
        monkeypatch.setattr(cfg, "settings", Settings(_env_file=None))
        (tmp_path / "openclaw.json").write_text(
            json.dumps(
                {
                    "agents": {
                        "defaults": {"workspace": "workspace"},
                        "entries": {
                            "my-research": {
                                "workspace": "workspaces/my-research"
                            },
                        },
                    }
                }
            ),
            encoding="utf-8",
        )

        transcript = "a0a1cfbc-3068-4964-9357-3c84823b3293"
        session_key = (
            "agent:main:openresponses-user:openwebui:"
            "fc53337d-4ff7-430a-bdc4-55ceb56ce2c0:chat:"
            "48fc27ae-3a6a-4b2c-b8aa-0b487e3cb063"
        )
        db_path = tmp_path / "agents" / "main" / "agent" / "openclaw-agent.sqlite"
        db_path.parent.mkdir(parents=True)
        connection = sqlite3.connect(db_path)
        connection.execute(
            "CREATE TABLE session_nodes (session_key TEXT, current_session_id TEXT)"
        )
        connection.execute(
            "INSERT INTO session_nodes (session_key, current_session_id) VALUES (?, ?)",
            (session_key, transcript),
        )
        connection.commit()
        connection.close()

        assert openclaw_agent_id_from_transcript(tmp_path, f"{transcript}:0") == "main"
        routed = local_agent_options_for_session(f"{transcript}:0")
        assert isinstance(routed, dict)
        assert routed["cwd"] == [str(tmp_path / "workspace")]

        assert openclaw_agent_id_from_transcript(tmp_path, f"{transcript}:12") == "main"
        assert openclaw_agent_id_from_transcript(
            tmp_path, "00000000-0000-4000-8000-000000000000:0"
        ) is None
        assert openclaw_agent_id_from_transcript(tmp_path, "not-a-uuid:0") is None

        older = "6be3b645-0ca5-4428-baba-cd79ebb3608f"
        other_db = tmp_path / "agents" / "research" / "agent" / "openclaw-agent.sqlite"
        other_db.parent.mkdir(parents=True)
        connection = sqlite3.connect(other_db)
        connection.execute(
            "CREATE TABLE session_windows (session_id TEXT, session_key TEXT)"
        )
        connection.execute(
            "INSERT INTO session_windows (session_id, session_key) VALUES (?, ?)",
            (older, "agent:my-research:openai-user:openwebui:user:chat:room"),
        )
        connection.commit()
        connection.close()
        assert openclaw_agent_id_from_transcript(tmp_path, f"{older}:1") == "my-research"
        older_routed = local_agent_options_for_session(f"{older}:1")
        assert isinstance(older_routed, dict)
        assert older_routed["cwd"] == [str(tmp_path / "workspaces" / "my-research")]

    def test_agent_workspace_dir_uses_configured_absolute_paths(
        self, tmp_path
    ) -> None:
        from cursorpipe._user_workspace import agent_workspace_dir

        state = tmp_path / "state"
        coordinator = state / "workspace" / "coordinator"
        tenant = state / "workspaces" / "tenant-a"
        (tmp_path / "openclaw.json").write_text(
            json.dumps(
                {
                    "agents": {
                        "defaults": {"workspace": str(state / "workspace")},
                        "entries": {
                            "coordinator": {"workspace": str(coordinator)},
                            "tenant-a": {"workspace": str(tenant)},
                        },
                    }
                }
            ),
            encoding="utf-8",
        )

        assert agent_workspace_dir(tmp_path, "main") == state / "workspace"
        assert agent_workspace_dir(tmp_path, "coordinator") == coordinator
        assert agent_workspace_dir(tmp_path, "tenant-a") == tenant
        assert agent_workspace_dir(tmp_path, "writer") == state / "workspace"


@pytest.mark.unit
class TestLibrarySearchScope:
    def test_appends_only_missing_library_patterns(self, tmp_path) -> None:
        from cursorpipe._search_scope import (
            LIBRARY_IGNORE_PATTERNS,
            ensure_library_search_excludes,
        )

        ignore = tmp_path / ".cursorignore"
        ignore.write_text("npm/\nnode_modules/\n", encoding="utf-8")

        added = ensure_library_search_excludes(tmp_path)
        assert "npm/" not in added
        assert "node_modules/" not in added
        assert "**/.venv/" in added

        text = ignore.read_text(encoding="utf-8")
        for pattern in LIBRARY_IGNORE_PATTERNS:
            assert pattern in text
        assert ensure_library_search_excludes(tmp_path) == []
        assert text.count("npm/") == ignore.read_text(encoding="utf-8").count("npm/")


@pytest.mark.unit
class TestSessionUserEnv:
    def test_resolve_user_id_prefers_x_user_id_header(self) -> None:
        from cursorpipe._session_env import resolve_user_id_value

        assert resolve_user_id_value("sess-1", "user-42") == "user-42"
        assert resolve_user_id_value("sess-1", "") == "sess-1"
        assert resolve_user_id_value("sess-1", None) == "sess-1"

    def test_local_agent_options_for_session_includes_env_vars(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path,
    ) -> None:
        from cursorpipe._config import Settings, local_agent_options_for_session

        monkeypatch.setenv("CURSORPIPE_WORKSPACE", str(tmp_path))
        monkeypatch.setenv("CURSORPIPE_USER_WORKSPACE_MODE", "off")
        monkeypatch.setenv("CURSORPIPE_SESSION_USER_ID_ENV", "true")
        monkeypatch.setenv("CURSORPIPE_SESSION_USER_ID_ENV_VAR", "X_USER_ID")
        from cursorpipe import _config as cfg

        monkeypatch.setattr(cfg, "settings", Settings(_env_file=None))

        wire = local_agent_options_for_session("chat-abc", user_id_value="u-99")
        assert isinstance(wire, dict)
        assert wire["envVars"]["X_USER_ID"] == "u-99"
        env_file = tmp_path / ".cursorpipe" / "sessions" / "chat-abc.env"
        assert env_file.is_file(), wire.get("envVars")
        assert "export X_USER_ID='u-99'" in env_file.read_text()


# =========================================================================
# Thinking / thinking_level config
# =========================================================================


@pytest.mark.unit
class TestThinkingConfig:
    """Tests for CURSORPIPE_THINKING_LEVEL and backward-compat EXPOSE_THINKING."""

    def _settings(self, monkeypatch: pytest.MonkeyPatch, **env: str):
        """Helper: clear thinking-related env vars then set the provided ones."""
        from cursorpipe._config import Settings

        monkeypatch.delenv("CURSORPIPE_THINKING_LEVEL", raising=False)
        monkeypatch.delenv("CURSORPIPE_EXPOSE_THINKING", raising=False)
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        return Settings(_env_file=None)

    def test_default_is_off(self, monkeypatch: pytest.MonkeyPatch) -> None:
        s = self._settings(monkeypatch)
        assert s.thinking_level == "off"
        assert s.thinking_param is None

    def test_low_level(self, monkeypatch: pytest.MonkeyPatch) -> None:
        s = self._settings(monkeypatch, CURSORPIPE_THINKING_LEVEL="low")
        assert s.thinking_level == "low"
        assert s.thinking_param == "low"

    def test_high_level(self, monkeypatch: pytest.MonkeyPatch) -> None:
        s = self._settings(monkeypatch, CURSORPIPE_THINKING_LEVEL="high")
        assert s.thinking_level == "high"
        assert s.thinking_param == "high"

    def test_off_level_returns_none_param(self, monkeypatch: pytest.MonkeyPatch) -> None:
        s = self._settings(monkeypatch, CURSORPIPE_THINKING_LEVEL="off")
        assert s.thinking_param is None

    def test_legacy_expose_thinking_true_maps_to_high(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """CURSORPIPE_EXPOSE_THINKING=true must upgrade thinking_level to 'high'."""
        s = self._settings(monkeypatch, CURSORPIPE_EXPOSE_THINKING="true")
        assert s.thinking_level == "high"
        assert s.thinking_param == "high"

    def test_legacy_expose_thinking_false_leaves_off(self, monkeypatch: pytest.MonkeyPatch) -> None:
        s = self._settings(monkeypatch, CURSORPIPE_EXPOSE_THINKING="false")
        assert s.thinking_level == "off"
        assert s.thinking_param is None

    def test_thinking_level_wins_over_expose_thinking(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Explicit CURSORPIPE_THINKING_LEVEL takes precedence over old EXPOSE_THINKING."""
        s = self._settings(
            monkeypatch,
            CURSORPIPE_THINKING_LEVEL="low",
            CURSORPIPE_EXPOSE_THINKING="true",
        )
        assert s.thinking_level == "low"
        assert s.thinking_param == "low"


# =========================================================================
# _agent_options — ModelSelection with thinking param
# =========================================================================


@pytest.mark.unit
class TestAgentOptions:
    """Tests that _agent_options() builds the correct AgentOptions payload."""

    def test_no_thinking_uses_plain_model_string(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CURSORPIPE_THINKING_LEVEL", "off")
        monkeypatch.setenv("CURSORPIPE_EXPOSE_THINKING", "false")

        # Re-import after env change so settings is fresh
        import importlib
        import cursorpipe._config as cfg_mod
        importlib.reload(cfg_mod)
        import cursorpipe._client as client_mod
        importlib.reload(client_mod)

        opts = client_mod._agent_options("composer-2.5")
        # model should be plain string, not a ModelSelection
        from cursor_sdk import ModelSelection
        assert not isinstance(opts.model, ModelSelection), (
            "Expected plain string model when thinking is off"
        )
        assert opts.model == "composer-2.5"

    def test_thinking_high_uses_model_selection(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CURSORPIPE_THINKING_LEVEL", "high")
        monkeypatch.delenv("CURSORPIPE_EXPOSE_THINKING", raising=False)

        import importlib
        import cursorpipe._config as cfg_mod
        importlib.reload(cfg_mod)
        import cursorpipe._client as client_mod
        importlib.reload(client_mod)

        opts = client_mod._agent_options("composer-2.5")
        from cursor_sdk import ModelSelection, ModelParameterValue
        assert isinstance(opts.model, ModelSelection), (
            "Expected ModelSelection when thinking_level=high"
        )
        assert opts.model.id == "composer-2.5"
        params = {p.id: p.value for p in opts.model.params}
        assert params.get("thinking") == "high"

    def test_thinking_low_uses_model_selection(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CURSORPIPE_THINKING_LEVEL", "low")
        monkeypatch.delenv("CURSORPIPE_EXPOSE_THINKING", raising=False)

        import importlib
        import cursorpipe._config as cfg_mod
        importlib.reload(cfg_mod)
        import cursorpipe._client as client_mod
        importlib.reload(client_mod)

        opts = client_mod._agent_options("composer-2.5")
        from cursor_sdk import ModelSelection
        assert isinstance(opts.model, ModelSelection)
        params = {p.id: p.value for p in opts.model.params}
        assert params.get("thinking") == "low"

    def test_grok_4_7_thinking_level_uses_reasoning_effort(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Grok ignores the global level and always sends medium plus fast."""
        monkeypatch.setenv("CURSORPIPE_THINKING_LEVEL", "low")
        monkeypatch.delenv("CURSORPIPE_EXPOSE_THINKING", raising=False)

        import importlib
        import cursorpipe._config as cfg_mod
        importlib.reload(cfg_mod)
        import cursorpipe._client as client_mod
        importlib.reload(client_mod)

        opts = client_mod._agent_options("grok-4.7")
        from cursor_sdk import ModelSelection
        assert isinstance(opts.model, ModelSelection)
        assert opts.model.id == "grok-4.7"
        params = {p.id: p.value for p in opts.model.params}
        assert params.get("reasoning_effort") == "medium"
        assert params.get("context") == "256k"
        assert params.get("fast") == "true"
        assert "thinking" not in params

    def test_grok_when_thinking_off_still_high_fast(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Thinking off still sends the fixed Grok parameters, including a prefixed id."""
        monkeypatch.setenv("CURSORPIPE_THINKING_LEVEL", "off")
        monkeypatch.setenv("CURSORPIPE_EXPOSE_THINKING", "false")

        import importlib
        import cursorpipe._config as cfg_mod
        importlib.reload(cfg_mod)
        import cursorpipe._client as client_mod
        importlib.reload(client_mod)

        from cursor_sdk import ModelSelection
        opts = client_mod._agent_options("cursor-local/grok-4.7")
        assert isinstance(opts.model, ModelSelection)
        assert opts.model.id == "cursor-local/grok-4.7"
        params = {p.id: p.value for p in opts.model.params}
        assert params == {
            "context": "256k",
            "reasoning_effort": "medium",
            "fast": "true",
        }

        from cursorpipe._session_store import _session_model_selection
        selected = _session_model_selection("grok-4.6", None)
        assert isinstance(selected, ModelSelection)
        session_params = {p.id: p.value for p in selected.params}
        assert session_params["reasoning_effort"] == "medium"
        assert session_params["fast"] == "true"

    def test_cursor_params_creates_model_selection(self) -> None:
        """Explicit cursor_params build ModelSelection regardless of THINKING_LEVEL."""
        import importlib
        import cursorpipe._config as cfg_mod
        importlib.reload(cfg_mod)
        import cursorpipe._client as client_mod
        importlib.reload(client_mod)

        from cursor_sdk import ModelSelection
        opts = client_mod._agent_options("gpt-5.5", cursor_params={"reasoning": "medium"})
        assert isinstance(opts.model, ModelSelection)
        assert opts.model.id == "gpt-5.5"
        params = {p.id: p.value for p in opts.model.params}
        assert params["reasoning"] == "medium"

    def test_cursor_params_multiple_params_all_passed(self) -> None:
        """Multiple cursor_params entries each become a ModelParameterValue."""
        import importlib
        import cursorpipe._config as cfg_mod
        importlib.reload(cfg_mod)
        import cursorpipe._client as client_mod
        importlib.reload(client_mod)

        from cursor_sdk import ModelSelection
        opts = client_mod._agent_options(
            "claude-opus-4-8",
            cursor_params={"thinking": "true", "effort": "medium"},
        )
        assert isinstance(opts.model, ModelSelection)
        params = {p.id: p.value for p in opts.model.params}
        assert params["thinking"] == "true"
        assert params["effort"] == "medium"

    def test_cursor_params_overrides_thinking_level(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """cursor_params must take priority over CURSORPIPE_THINKING_LEVEL."""
        monkeypatch.setenv("CURSORPIPE_THINKING_LEVEL", "high")
        monkeypatch.delenv("CURSORPIPE_EXPOSE_THINKING", raising=False)

        import importlib
        import cursorpipe._config as cfg_mod
        importlib.reload(cfg_mod)
        import cursorpipe._client as client_mod
        importlib.reload(client_mod)

        from cursor_sdk import ModelSelection
        opts = client_mod._agent_options(
            "claude-opus-4-8",
            cursor_params={"effort": "low"},
        )
        assert isinstance(opts.model, ModelSelection)
        params = {p.id: p.value for p in opts.model.params}
        # cursor_params wins; global thinking=high must NOT bleed in
        assert params.get("effort") == "low"
        assert "thinking" not in params


# =========================================================================
# ModelCard cursor_parameters schema
# =========================================================================


@pytest.mark.unit
class TestModelCardSchema:
    """Tests for the cursor_parameters extension field on ModelCard."""

    def test_model_card_without_params(self) -> None:
        from cursorpipe_server.schemas import ModelCard

        card = ModelCard(id="composer-2.5")
        assert card.cursor_parameters == []

    def test_model_card_with_thinking_param(self) -> None:
        from cursorpipe_server.schemas import ModelCard, ModelParamDef, ModelParamValueDef

        card = ModelCard(
            id="composer-2.5",
            cursor_parameters=[
                ModelParamDef(
                    id="thinking",
                    display_name="Thinking",
                    values=[
                        ModelParamValueDef(value="low", display_name="Low"),
                        ModelParamValueDef(value="high", display_name="High"),
                    ],
                )
            ],
        )
        assert len(card.cursor_parameters) == 1
        param = card.cursor_parameters[0]
        assert param.id == "thinking"
        assert len(param.values) == 2
        assert param.values[0].value == "low"
        assert param.values[1].value == "high"

    def test_model_card_serializes_cursor_parameters(self) -> None:
        from cursorpipe_server.schemas import ModelCard, ModelParamDef, ModelParamValueDef

        card = ModelCard(
            id="composer-2.5",
            cursor_parameters=[
                ModelParamDef(
                    id="thinking",
                    values=[ModelParamValueDef(value="high", display_name="High")],
                )
            ],
        )
        data = card.model_dump()
        assert "cursor_parameters" in data
        assert data["cursor_parameters"][0]["id"] == "thinking"


# =========================================================================
# Current-turn images
# =========================================================================


@pytest.mark.unit
class TestCurrentTurnImages:
    def test_data_uri_and_https_are_sdk_images(self) -> None:
        from cursorpipe._client import UserMessage, _outbound_message, sdk_images_from_content
        from cursorpipe_server.routes.completions import _current_turn_images

        data_url = "data:image/png;base64,aGVsbG8="
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "舊圖"},
                    {"type": "image_url", "image_url": {"url": "https://example.test/old.png"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "看這張"},
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "image_url", "image_url": {"url": "ftp://example.test/nope.png"}},
                ],
            },
        ]
        images = _current_turn_images(messages)
        assert len(images) == 1
        assert images[0].data == "aGVsbG8="
        assert images[0].mime_type == "image/png"
        parsed = sdk_images_from_content(messages[1]["content"])
        assert parsed[0].url is None
        sent = _outbound_message("看這張", images)
        assert isinstance(sent, UserMessage)
        assert sent.text == "看這張"
        assert sent.images == tuple(images) or list(sent.images) == images
        assert _outbound_message("只有字", []) == "只有字"

    def test_https_image_keeps_url(self) -> None:
        from cursorpipe._client import sdk_images_from_content

        images = sdk_images_from_content(
            [{"type": "image_url", "image_url": "https://example.test/shot.png"}]
        )
        assert len(images) == 1
        assert images[0].url == "https://example.test/shot.png"
        assert images[0].data is None


# =========================================================================
# _flatten_messages
# =========================================================================


@pytest.mark.unit
class TestFlattenMessages:
    def _flatten(self, messages: list[dict]) -> tuple[str, str]:
        from cursorpipe._client import _flatten_messages

        return _flatten_messages(messages)

    def test_system_and_user(self) -> None:
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ]
        prompt, system = self._flatten(messages)
        assert "Hello" in prompt
        assert "You are helpful." in system

    def test_only_user(self) -> None:
        messages = [{"role": "user", "content": "Hi"}]
        prompt, system = self._flatten(messages)
        assert "Hi" in prompt
        assert system == ""

    def test_only_system(self) -> None:
        messages = [{"role": "system", "content": "Context only"}]
        prompt, system = self._flatten(messages)
        assert prompt == ""
        assert "Context only" in system

    def test_list_content_blocks(self) -> None:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Part one"},
                    {"type": "text", "text": " part two"},
                    {"type": "image_url", "text": "ignored"},
                ],
            }
        ]
        prompt, _ = self._flatten(messages)
        assert "Part one" in prompt
        assert "part two" in prompt
        assert "ignored" not in prompt

    def test_none_content_treated_as_empty(self) -> None:
        messages = [{"role": "user", "content": None}]
        prompt, system = self._flatten(messages)
        # Should not raise; empty content produces empty string
        assert isinstance(prompt, str)

    def test_assistant_messages_included_in_prompt(self) -> None:
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
            {"role": "user", "content": "Goodbye"},
        ]
        prompt, _ = self._flatten(messages)
        assert "assistant: Hi there" in prompt

    def test_account_context_is_prepended_to_user_text(self) -> None:
        from cursorpipe._client import prepend_account_context

        block = (
            "[JUSTAR_ACCOUNT_CONTEXT_BEGIN]\n"
            "Tenant ID: T123\n"
            "Agent ID: main\n"
            "[JUSTAR_ACCOUNT_CONTEXT_END]"
        )
        messages = [
            {"role": "system", "content": f"OpenClaw policy\n\n{block}\n\nmore policy"},
            {"role": "user", "content": "請問 account_id"},
        ]
        prompt, _system = self._flatten(messages)
        sent = prepend_account_context(prompt, messages)
        assert sent.startswith(block)
        assert "以上是參考資訊" in sent
        assert sent.index(block) < sent.index("請問 account_id")
        assert "OpenClaw policy" not in sent

    def test_followup_skips_delimited_runtime_and_keeps_envelope_question(self) -> None:
        from types import SimpleNamespace

        from cursorpipe_server.routes.completions import _stateful_prompt

        runtime = (
            "<<<BEGIN_OPENCLAW_INTERNAL_CONTEXT>>>\n"
            "OpenClaw runtime context for the active user request in this turn.\n"
            "<tenant-context>tenant-b</tenant-context>\n"
            "<<<END_OPENCLAW_INTERNAL_CONTEXT>>>"
        )
        envelope = (
            "[Chat messages since your last reply - for context]\n"
            "User: hello\n"
            "Assistant: menu\n"
            "[Current message - respond to this]\n"
            "User: 有今天建立的活動嗎?"
        )
        messages = [
            SimpleNamespace(role="user", content="hello"),
            SimpleNamespace(role="assistant", content="menu"),
            SimpleNamespace(role="user", content=envelope),
            SimpleNamespace(role="user", content=runtime),
        ]
        sent = _stateful_prompt(messages, initial=False)
        assert "有今天建立的活動嗎?" in sent
        assert sent.endswith("有今天建立的活動嗎?")
        assert "<<<BEGIN_OPENCLAW_INTERNAL_CONTEXT>>>" in sent
        assert "hello" not in sent

    def test_followup_prompt_includes_account_context(self) -> None:
        from types import SimpleNamespace

        from cursorpipe_server.routes.completions import _stateful_prompt

        block = (
            "[JUSTAR_ACCOUNT_CONTEXT_BEGIN]\n"
            "Account ID: 1144\n"
            "[JUSTAR_ACCOUNT_CONTEXT_END]"
        )
        messages = [
            SimpleNamespace(role="system", content=block),
            SimpleNamespace(role="user", content="上一題"),
            SimpleNamespace(role="assistant", content="上一答"),
            SimpleNamespace(role="user", content="你的 account_id 是多少"),
        ]
        sent = _stateful_prompt(messages, initial=False)
        assert sent.startswith(block)
        assert sent.endswith("你的 account_id 是多少")
        assert "上一題" not in sent


# =========================================================================
# CompletionResult / StreamChunk dataclasses
# =========================================================================


@pytest.mark.unit
class TestResultDataclasses:
    def test_completion_result_defaults(self) -> None:
        from cursorpipe._client import CompletionResult

        r = CompletionResult(text="hello")
        assert r.finish_reason == "stop"
        assert r.actual_model is None
        assert r.duration_ms == 0
        assert r.run_id is None
        assert r.agent_id is None
        assert r.thinking is None
        assert r.thinking_duration_ms == 0

    def test_completion_result_populated(self) -> None:
        from cursorpipe._client import CompletionResult

        r = CompletionResult(
            text="answer",
            finish_reason="stop",
            actual_model="composer-2.5",
            duration_ms=500,
            run_id="run-abc",
            agent_id="agent-xyz",
        )
        assert r.text == "answer"
        assert r.actual_model == "composer-2.5"
        assert r.duration_ms == 500

    def test_stream_chunk_text(self) -> None:
        from cursorpipe._client import StreamChunk

        chunk = StreamChunk(type="text", text="hello")
        assert chunk.type == "text"
        assert chunk.text == "hello"
        assert chunk.thinking_duration_ms == 0

    def test_stream_chunk_thinking(self) -> None:
        from cursorpipe._client import StreamChunk

        chunk = StreamChunk(type="thinking", text="hmm...", thinking_duration_ms=300)
        assert chunk.type == "thinking"
        assert chunk.thinking_duration_ms == 300


@pytest.mark.unit
class TestUsageMapping:
    def test_token_usage_to_openai(self) -> None:
        from cursor_sdk.types import TokenUsage

        from cursorpipe_server.usage import token_usage_to_openai

        usage = token_usage_to_openai(
            TokenUsage(
                input_tokens=100,
                output_tokens=50,
                cache_read_tokens=20,
                cache_write_tokens=5,
                total_tokens=150,
                reasoning_tokens=10,
            )
        )
        assert usage.prompt_tokens == 100
        assert usage.completion_tokens == 50
        assert usage.total_tokens == 150
        assert usage.prompt_tokens_details is not None
        assert usage.prompt_tokens_details.cached_tokens == 20
        assert usage.completion_tokens_details is not None
        assert usage.completion_tokens_details.reasoning_tokens == 10


# =========================================================================
# SessionEntry
# =========================================================================


@pytest.mark.unit
class TestSessionEntry:
    def _make_entry(self, session_id: str = "sess-1", model: str = "composer-2.5"):
        from cursorpipe._session_store import SessionEntry

        return SessionEntry(session_id=session_id, agent=MagicMock(), model=model)

    def test_not_expired_immediately(self) -> None:
        entry = self._make_entry()
        assert not entry.is_expired(ttl_minutes=30)

    def test_expired_after_ttl(self) -> None:
        from cursorpipe._session_store import SessionEntry

        entry = SessionEntry(session_id="s", agent=MagicMock(), model="m")
        # Backdate last_used_at
        entry.last_used_at = datetime.now(timezone.utc) - timedelta(minutes=31)
        assert entry.is_expired(ttl_minutes=30)

    def test_touch_resets_last_used(self) -> None:
        from cursorpipe._session_store import SessionEntry

        entry = SessionEntry(session_id="s", agent=MagicMock(), model="m")
        entry.last_used_at = datetime.now(timezone.utc) - timedelta(minutes=20)
        entry.touch()
        # After touch, should not be expired with a 30-minute TTL
        assert not entry.is_expired(ttl_minutes=30)

    def test_to_dict_keys(self) -> None:
        entry = self._make_entry(session_id="sess-abc", model="composer-2.5")
        d = entry.to_dict()
        assert d["id"] == "sess-abc"
        assert d["model"] == "composer-2.5"
        assert "created_at" in d
        assert "last_used_at" in d


# =========================================================================
# SessionStore
# =========================================================================


@pytest.mark.unit
class TestSessionStore:
    def _make_store(self):
        from cursorpipe._session_store import SessionStore

        return SessionStore()

    def _make_mock_client(self):
        client = AsyncMock()
        agent = AsyncMock()
        agent.close = AsyncMock()
        client.agents.create = AsyncMock(return_value=agent)
        return client, agent

    async def test_get_or_create_creates_once(self) -> None:
        store = self._make_store()
        client, agent = self._make_mock_client()

        e1 = await store.get_or_create("sess-1", "composer-2.5", client)
        e2 = await store.get_or_create("sess-1", "composer-2.5", client)

        assert e1 is e2
        assert client.agents.create.call_count == 1

    async def test_get_or_create_different_sessions(self) -> None:
        store = self._make_store()
        client, _ = self._make_mock_client()

        e1 = await store.get_or_create("sess-A", "composer-2.5", client)
        e2 = await store.get_or_create("sess-B", "composer-2.5", client)

        assert e1 is not e2
        assert client.agents.create.call_count == 2

    async def test_delete_returns_true_for_known(self) -> None:
        store = self._make_store()
        client, _ = self._make_mock_client()

        await store.get_or_create("sess-1", "composer-2.5", client)
        result = await store.delete("sess-1")
        assert result is True

    async def test_delete_returns_false_for_unknown(self) -> None:
        store = self._make_store()
        result = await store.delete("nonexistent")
        assert result is False

    async def test_list_all_snapshot(self) -> None:
        store = self._make_store()
        client, _ = self._make_mock_client()

        assert store.list_all() == []
        await store.get_or_create("sess-X", "composer-2.5", client)
        entries = store.list_all()
        assert len(entries) == 1
        assert entries[0].session_id == "sess-X"

    async def test_model_stored_on_entry(self) -> None:
        store = self._make_store()
        client, _ = self._make_mock_client()

        entry = await store.get_or_create("sess-1", "gpt-5.4-mini", client)
        assert entry.model == "gpt-5.4-mini"


# =========================================================================
# Schemas
# =========================================================================


@pytest.mark.unit
class TestSchemas:
    def test_request_ignores_unknown_fields(self) -> None:
        from cursorpipe_server.schemas import ChatCompletionRequest

        # Unknown OpenAI fields must not cause 422
        req = ChatCompletionRequest(
            model="composer-2.5",
            messages=[{"role": "user", "content": "hi"}],
            logit_bias={"50256": -100},
            top_p=0.9,
            frequency_penalty=0.5,
        )
        assert req.model == "composer-2.5"

    def test_request_parses_stream_options(self) -> None:
        from cursorpipe_server.schemas import ChatCompletionRequest

        req = ChatCompletionRequest(
            model="composer-2.5",
            messages=[{"role": "user", "content": "hi"}],
            stream_options={"include_usage": True},
        )
        assert req.stream_options is not None
        assert req.stream_options.include_usage is True

    def test_request_requires_messages(self) -> None:
        from cursorpipe_server.schemas import ChatCompletionRequest

        with pytest.raises(ValidationError):
            ChatCompletionRequest(model="composer-2.5", messages=[])

    def test_cursor_metadata_defaults(self) -> None:
        from cursorpipe_server.schemas import CursorMetadata

        meta = CursorMetadata()
        assert meta.duration_ms == 0
        assert meta.run_id is None
        assert meta.agent_id is None
        assert meta.session_id is None
        assert meta.thinking is None
        assert meta.thinking_duration_ms == 0

    def test_response_has_cursor_metadata(self) -> None:
        from cursorpipe_server.schemas import (
            ChatCompletionChoice,
            ChatCompletionMessage,
            ChatCompletionResponse,
        )

        resp = ChatCompletionResponse(
            model="composer-2.5",
            choices=[
                ChatCompletionChoice(
                    message=ChatCompletionMessage(content="hello"),
                )
            ],
        )
        assert hasattr(resp, "cursor_metadata")
        assert resp.cursor_metadata.duration_ms == 0


# =========================================================================
# Message role normalization
# =========================================================================


@pytest.mark.unit
class TestChatMessageRoleNormalization:
    def test_developer_maps_to_system(self) -> None:
        from cursorpipe_server.schemas import ChatCompletionRequest

        req = ChatCompletionRequest(
            model="gpt-5.6",
            messages=[{"role": "developer", "content": "Be concise."}],
        )
        assert req.messages[0].role == "system"

    def test_function_maps_to_tool(self) -> None:
        from cursorpipe_server.schemas import ChatCompletionRequest

        req = ChatCompletionRequest(
            model="composer-2.5",
            messages=[{"role": "function", "content": "{}", "name": "get_weather"}],
        )
        assert req.messages[0].role == "tool"

    def test_tool_result_camel_case_maps_to_tool(self) -> None:
        from cursorpipe_server.schemas import ChatCompletionRequest

        req = ChatCompletionRequest(
            model="gpt-5.6",
            messages=[{"role": "toolResult", "content": "ok", "name": "x"}],
        )
        assert req.messages[0].role == "tool"

    def test_unknown_role_still_rejected(self) -> None:
        import pytest
        from pydantic import ValidationError

        from cursorpipe_server.schemas import ChatCompletionRequest

        with pytest.raises(ValidationError):
            ChatCompletionRequest(
                model="composer-2.5",
                messages=[{"role": "model", "content": "nope"}],
            )


# =========================================================================
# cursor_params request field
# =========================================================================


@pytest.mark.unit
class TestCursorParamsSchema:
    """Tests for the cursor_params extension field on request models."""

    def test_chat_request_cursor_params_none_by_default(self) -> None:
        from cursorpipe_server.schemas import ChatCompletionRequest

        req = ChatCompletionRequest(
            model="composer-2.5",
            messages=[{"role": "user", "content": "hi"}],
        )
        assert req.cursor_params is None

    def test_chat_request_accepts_cursor_params(self) -> None:
        from cursorpipe_server.schemas import ChatCompletionRequest

        req = ChatCompletionRequest(
            model="gpt-5.5",
            messages=[{"role": "user", "content": "hi"}],
            cursor_params={"reasoning": "medium"},
        )
        assert req.cursor_params == {"reasoning": "medium"}

    def test_chat_request_accepts_multiple_cursor_params(self) -> None:
        from cursorpipe_server.schemas import ChatCompletionRequest

        req = ChatCompletionRequest(
            model="claude-opus-4-8",
            messages=[{"role": "user", "content": "hi"}],
            cursor_params={"thinking": "true", "effort": "medium", "context": "1m"},
        )
        assert req.cursor_params == {"thinking": "true", "effort": "medium", "context": "1m"}

    def test_create_session_request_cursor_params_none_by_default(self) -> None:
        from cursorpipe_server.schemas import CreateSessionRequest

        req = CreateSessionRequest(model="composer-2.5")
        assert req.cursor_params is None

    def test_create_session_request_accepts_cursor_params(self) -> None:
        from cursorpipe_server.schemas import CreateSessionRequest

        req = CreateSessionRequest(model="gpt-5.5", cursor_params={"reasoning": "high"})
        assert req.cursor_params == {"reasoning": "high"}


# =========================================================================
# Error handlers
# =========================================================================


@pytest.mark.unit
class TestErrorHandlers:
    async def _call_handler(self, handler, exc):
        """Call a handler and return its JSON content."""
        from starlette.requests import Request
        from starlette.testclient import TestClient

        # Build a minimal mock request
        mock_request = MagicMock()
        response = await handler(mock_request, exc)
        return response.status_code, response.body

    async def test_validation_error_shape(self) -> None:
        from fastapi.exceptions import RequestValidationError

        from cursorpipe_server.errors import validation_error_handler

        exc = RequestValidationError(
            errors=[{"loc": ("body", "messages"), "msg": "field required", "type": "missing"}]
        )
        request = MagicMock()
        response = await validation_error_handler(request, exc)
        import json

        body = json.loads(response.body)
        assert response.status_code == 422
        assert "error" in body
        assert body["error"]["type"] == "invalid_request_error"

    async def test_validation_error_includes_received_role(self) -> None:
        from fastapi.exceptions import RequestValidationError

        from cursorpipe_server.errors import validation_error_handler

        exc = RequestValidationError(
            errors=[
                {
                    "loc": ("body", "messages", 0, "role"),
                    "msg": "Input should be 'system', 'user', 'assistant' or 'tool'",
                    "type": "literal_error",
                    "input": "model",
                }
            ]
        )
        response = await validation_error_handler(MagicMock(), exc)
        import json

        body = json.loads(response.body)
        assert "received 'model'" in body["error"]["message"]

    async def test_generic_error_returns_500(self) -> None:
        from cursorpipe_server.errors import generic_error_handler

        request = MagicMock()
        response = await generic_error_handler(request, RuntimeError("boom"))
        assert response.status_code == 500


@pytest.mark.unit
class TestGeneratedAssets:
    def test_find_new_images_after_write(self, tmp_path, monkeypatch) -> None:
        from cursorpipe._config import settings
        from cursorpipe._generated_assets import (
            find_new_generated_images,
            snapshot_generated_assets,
        )

        projects = tmp_path / ".cursor" / "projects" / "demo" / "assets"
        projects.mkdir(parents=True)
        monkeypatch.setattr(
            "pathlib.Path.home", lambda: tmp_path  # type: ignore[arg-type]
        )
        monkeypatch.setattr(settings, "workspace", str(tmp_path))

        before = snapshot_generated_assets()
        img = projects / "team.png"
        img.write_bytes(b"\x89PNG\r\n\x1a\n")
        found = find_new_generated_images(before)
        assert len(found) == 1
        assert found[0].name == "team.png"


@pytest.mark.unit
class TestOpenWebUIFiles:
    def test_parse_file_id_variants(self) -> None:
        from cursorpipe._openwebui_files import _parse_file_id

        assert _parse_file_id({"id": "abc-123"}) == "abc-123"
        assert _parse_file_id({"data": {"id": "nested"}}) == "nested"
        assert _parse_file_id({"data": [{"id": "list-id"}]}) == "list-id"
        assert _parse_file_id({}) is None


@pytest.mark.unit
class TestDeliveryChoice:
    def test_image_defaults_to_media(self) -> None:
        from pathlib import Path

        from cursorpipe._delivery import DELIVERY_MEDIA, classify_delivery

        assert classify_delivery(Path("output/plot.png"), "畫一張圖") == DELIVERY_MEDIA

    def test_html_defaults_to_open_terminal(self) -> None:
        from pathlib import Path

        from cursorpipe._delivery import DELIVERY_OPEN_TERMINAL, classify_delivery

        assert classify_delivery(Path("reports/daily.html"), "給我報表") == DELIVERY_OPEN_TERMINAL
        assert classify_delivery(Path("output/notes.md"), "") == DELIVERY_OPEN_TERMINAL
        assert classify_delivery(Path("output/rows.csv"), "") == DELIVERY_OPEN_TERMINAL

    def test_right_panel_request_moves_images(self) -> None:
        from pathlib import Path

        from cursorpipe._delivery import DELIVERY_OPEN_TERMINAL, classify_delivery

        assert classify_delivery(Path("shot.png"), "放到右側") == DELIVERY_OPEN_TERMINAL
        assert classify_delivery(Path("shot.png"), "show it in Open Terminal") == DELIVERY_OPEN_TERMINAL

    def test_media_request_keeps_documents_on_open_terminal(self) -> None:
        from pathlib import Path

        from cursorpipe._delivery import DELIVERY_MEDIA, DELIVERY_OPEN_TERMINAL, classify_delivery

        assert classify_delivery(Path("reports/daily.html"), "請用 MEDIA") == DELIVERY_OPEN_TERMINAL
        assert classify_delivery(Path("plot.png"), "請用 MEDIA 顯示") == DELIVERY_MEDIA

    def test_system_prompt_wrapper_does_not_count_as_the_question(self) -> None:
        from pathlib import Path

        from cursorpipe._delivery import DELIVERY_MEDIA, classify_delivery

        wrapped = (
            "[Open WebUI system prompt for this chat "
            "(set on the model, the chat's folder or by the user in Open WebUI; "
            "it comes with every message):] 右側資料夾\n\n"
            "畫一張圖"
        )
        assert classify_delivery(Path("plot.png"), wrapped) == DELIVERY_MEDIA

    def test_media_line_and_join(self) -> None:
        from cursorpipe._delivery import join_media_suffix, media_content_line

        line = media_content_line("http://owui/", "file-1")
        assert line == "MEDIA:http://owui/api/v1/files/file-1/content"
        assert join_media_suffix("完成", line) == "完成\n" + line
        assert join_media_suffix("", "") == ""

    def test_open_terminal_user_id(self) -> None:
        from cursorpipe._delivery import open_terminal_user_id

        uid = "f9805bfc-e9c7-45c4-91d4-788b37eda32f"
        assert open_terminal_user_id(None, f"{uid}:chat-1") == uid
        assert open_terminal_user_id(uid, "agent:tenant-a:ignored") == uid
        assert open_terminal_user_id(None, "agent:tenant-a:openwebui") is None

    def test_home_relative_path(self) -> None:
        from pathlib import Path

        from cursorpipe._delivery import home_relative_path

        assert home_relative_path(Path("/ws/output/reports/a.html")) == "output/reports/a.html"
        assert home_relative_path(Path("/ws/reports/a.md")) == "reports/a.md"
        assert home_relative_path(Path("/tmp/shot.png")) == "output/shot.png"


class _FakeResponse:
    def raise_for_status(self) -> None:
        return None


class _FakeHttp:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    async def post(self, url, headers=None, json=None):
        self.calls.append(("POST", url, headers, json))
        return _FakeResponse()

    async def get(self, url, headers=None, params=None):
        self.calls.append(("GET", url, headers, params))
        return _FakeResponse()


@pytest.mark.unit
class TestOpenTerminalPublish:
    async def test_writes_html_then_displays(self, tmp_path) -> None:
        from cursorpipe._delivery import publish_open_terminal_files

        report = tmp_path / "output" / "reports" / "daily.html"
        report.parent.mkdir(parents=True)
        report.write_text("<p>ok</p>", encoding="utf-8")
        http = _FakeHttp()
        written = await publish_open_terminal_files(
            [report],
            user_id="user-1",
            api_key="test-token",
            base_url="http://open-terminal.test",
            client=http,
        )
        assert written == ["output/reports/daily.html"]
        assert http.calls[0][0] == "POST"
        assert http.calls[0][1] == "http://open-terminal.test/files/write"
        assert http.calls[0][2]["x-user-id"] == "user-1"
        assert http.calls[0][2]["Authorization"] == "Bearer test-token"
        assert http.calls[0][3] == {"path": "output/reports/daily.html", "content": "<p>ok</p>"}
        assert http.calls[1][0] == "GET"
        assert http.calls[1][3] == {"path": "output/reports/daily.html"}

    async def test_missing_credentials_skips(self, tmp_path) -> None:
        from cursorpipe._delivery import publish_open_terminal_files

        report = tmp_path / "reports" / "a.md"
        report.parent.mkdir(parents=True)
        report.write_text("hi", encoding="utf-8")
        http = _FakeHttp()
        written = await publish_open_terminal_files(
            [report],
            user_id="",
            api_key="",
            client=http,
        )
        assert written == []
        assert http.calls == []


@pytest.mark.unit
class TestToolTrace:
    def test_label_reads_shell_command_and_redacts_token(self) -> None:
        from cursorpipe._tool_trace import label_tool_call

        name, target = label_tool_call(
            {"shellToolCall": {"args": {"command": "python3 run.py access_token=secret-token"}}}
        )
        assert name == "shell"
        assert "secret-token" not in target
        assert "python3 run.py" in target
        assert "<redacted>" in target

    def test_ledger_keeps_one_row_from_start_to_done(self) -> None:
        from cursorpipe._tool_trace import ToolLedger, note_interaction, note_tool_message

        class Update:
            def __init__(self, kind, call_id, tool_call):
                self.type = kind
                self.call_id = call_id
                self.tool_call = tool_call

        class Message:
            type = "tool_call"
            call_id = "c1"
            name = "Write"
            status = "completed"
            args = {"path": "tmp_script.py"}

        ledger = ToolLedger()
        note_interaction(
            ledger,
            Update("tool-call-started", "c1", {"name": "Write", "args": {"path": "tmp_script.py"}}),
        )
        note_tool_message(ledger, Message())
        rows = ledger.as_list()
        assert rows == [
            {
                "call_id": "c1",
                "name": "Write",
                "status": "completed",
                "target": "tmp_script.py",
            }
        ]
