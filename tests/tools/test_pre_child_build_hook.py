"""Tests for the generic ``pre_child_build`` plugin hook in delegate_tool.

Why: ``_build_child_agent`` hard-codes how a delegated child is constructed
(toolsets, model, provider, system prompt, iteration budget). Downstream
plugins need a construction-time seam to shape those params — e.g. apply a
named agent profile that grants the child MCP toolsets the orchestrator never
loaded (the toolset-bypass behaviour). The existing ``subagent_start`` hook
fires AFTER construction and is observer-only, so it cannot do this. This hook
is the generic, profile-agnostic seam fired immediately BEFORE ``AIAgent(...)``.
What: Verifies the hook fires with the resolved construction params and that a
plugin's whitelisted overrides (``enabled_toolsets``, ``model``, ``provider``,
``api_mode``, ``base_url``, ``max_iterations``, ``ephemeral_system_prompt``)
actually reach the constructed child. Uses a fake AIAgent that records its
construction kwargs, so the REAL ``_build_child_agent`` body runs end-to-end
without spinning a live agent.
Test: see the individual test docstrings below.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any, Dict

import pytest

import tools.delegate_tool as dt


class _FakeAIAgent:
    """Records the kwargs it was constructed with.

    Why: lets a test assert exactly what construction params reached the child
    without needing the real (heavy, network-touching) AIAgent.
    What: stores all kwargs on ``self.kwargs`` and exposes the handful of
    attributes ``_build_child_agent`` reads back after construction.
    Test: used as the ``AIAgent`` substitute in every test below.
    """

    last_kwargs: Dict[str, Any] = {}

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        type(self).last_kwargs = kwargs
        self.session_id = "fake-session"
        self.enabled_toolsets = kwargs.get("enabled_toolsets")
        self.model = kwargs.get("model")
        self._print_fn = None


@pytest.fixture()
def fake_parent():
    """A minimal parent agent with a broad toolset so intersection keeps tools.

    Why: _build_child_agent intersects requested toolsets against the parent's.
    A broad parent lets the test observe the *baseline* (pre-hook) behaviour so
    a hook-driven change is unambiguous.
    What: SimpleNamespace standing in for a real AIAgent parent.
    Test: used by all tests.
    """
    return SimpleNamespace(
        enabled_toolsets=["terminal", "file", "web"],
        model="parent/model",
        provider="parent-provider",
        base_url="https://parent.example",
        api_key="parent-key",
        api_mode="chat_completions",
        acp_command=None,
        acp_args=[],
        valid_tool_names=[],
        max_tokens=None,
        reasoning_config=None,
        prefill_messages=None,
        _fallback_chain=None,
        providers_allowed=None,
        providers_ignored=None,
        providers_order=None,
        provider_sort=None,
        openrouter_min_coding_score=None,
        _session_db=None,
        session_id="parent-session",
        _delegate_depth=0,
        _subagent_id=None,
        _current_turn_id="turn-1",
        _print_fn=None,
    )


@pytest.fixture(autouse=True)
def _patch_aiagent(monkeypatch):
    """Patch run_agent.AIAgent with the recording fake for every test.

    Why: _build_child_agent does ``from run_agent import AIAgent`` at call time;
    patching the attribute on the imported module makes the real function build
    the fake instead of a live agent.
    What: inserts a stub ``run_agent`` module exposing _FakeAIAgent.
    Test: implicit — all tests rely on it.
    """
    stub = SimpleNamespace(AIAgent=_FakeAIAgent)
    monkeypatch.setitem(sys.modules, "run_agent", stub)
    _FakeAIAgent.last_kwargs = {}
    yield


def _build(**overrides):
    """Call the real _build_child_agent with sane defaults.

    Why: keeps each test to just the param under test.
    What: thin wrapper supplying required args; returns the built fake child.
    Test: used by all tests.
    """
    params = dict(
        task_index=0,
        goal="do the thing",
        context=None,
        toolsets=None,
        model=None,
        max_iterations=25,
        task_count=1,
    )
    params.update(overrides)
    return dt._build_child_agent(parent_agent=overrides.pop("parent_agent"), **{k: v for k, v in params.items() if k != "parent_agent"})


# ── Hook firing ──────────────────────────────────────────────────────────────


def test_hook_fires_with_resolved_params(monkeypatch, fake_parent):
    """pre_child_build must fire once with the resolved construction params.

    Why: a plugin can only shape construction if it receives the real resolved
    values (not the raw tool args). The hook must expose at least goal,
    enabled_toolsets, model, max_iterations, role, task_index, parent_agent.
    What: registers a capturing fake invoke_hook, builds a child, asserts the
    hook saw a dict with those keys.
    Test: this assertion.
    """
    seen: list[dict] = []

    def fake_invoke_hook(hook_name, **kwargs):
        if hook_name == "pre_child_build":
            seen.append(kwargs)
        return []

    monkeypatch.setitem(
        sys.modules,
        "hermes_cli.plugins",
        SimpleNamespace(invoke_hook=fake_invoke_hook, has_hook=lambda n: True),
    )

    _build(parent_agent=fake_parent, toolsets=["terminal"])

    assert len(seen) == 1, f"pre_child_build must fire exactly once, saw {len(seen)}"
    params = seen[0]
    for key in ("goal", "enabled_toolsets", "model", "max_iterations", "role", "task_index", "parent_agent", "task_spec"):
        assert key in params, f"pre_child_build params missing {key!r}: {sorted(params)}"
    assert params["goal"] == "do the thing"
    assert isinstance(params["task_spec"], dict), "task_spec must be a dict (read-only plugin context)"


def test_no_hook_leaves_construction_unchanged(monkeypatch, fake_parent):
    """With no pre_child_build callbacks, the child is built exactly as before.

    Why: the seam must be a pure no-op when unused (upstream-safe, zero
    behaviour change for users without a plugin).
    What: invoke_hook returns [] (no plugin); assert child toolsets == baseline
    intersection and model inherits the parent.
    Test: this assertion.
    """
    monkeypatch.setitem(
        sys.modules,
        "hermes_cli.plugins",
        SimpleNamespace(invoke_hook=lambda *a, **k: [], has_hook=lambda n: False),
    )

    _build(parent_agent=fake_parent, toolsets=["terminal", "web"])

    kw = _FakeAIAgent.last_kwargs
    assert sorted(kw["enabled_toolsets"]) == ["terminal", "web"], kw["enabled_toolsets"]
    assert kw["model"] == "parent/model"


# ── Override application (load-bearing: toolset bypass) ───────────────────────


def test_hook_override_toolsets_bypasses_parent_intersection(monkeypatch, fake_parent):
    """A pre_child_build override of enabled_toolsets reaches the child verbatim.

    Why: THIS is the load-bearing behaviour — a profile must be able to grant
    the child MCP toolsets the parent never loaded (e.g. mcp-cluster-ops),
    bypassing the parent-intersection that would otherwise drop them.
    What: hook returns {"enabled_toolsets": ["mcp-cluster-ops", "terminal"]};
    assert the constructed child got exactly that list even though the parent
    does NOT have mcp-cluster-ops.
    Test: this assertion.
    """
    def fake_invoke_hook(hook_name, **kwargs):
        if hook_name == "pre_child_build":
            return [{"enabled_toolsets": ["mcp-cluster-ops", "terminal"]}]
        return []

    monkeypatch.setitem(
        sys.modules,
        "hermes_cli.plugins",
        SimpleNamespace(invoke_hook=fake_invoke_hook, has_hook=lambda n: True),
    )

    _build(parent_agent=fake_parent, toolsets=["terminal"])

    kw = _FakeAIAgent.last_kwargs
    assert kw["enabled_toolsets"] == ["mcp-cluster-ops", "terminal"], kw["enabled_toolsets"]
    assert "mcp-cluster-ops" in kw["enabled_toolsets"], "parent-less MCP toolset must bypass intersection via hook"


def test_hook_override_model_and_system_prompt(monkeypatch, fake_parent):
    """pre_child_build can override model and ephemeral_system_prompt.

    Why: profiles pin a specific model and replace the child system prompt.
    What: hook returns both overrides; assert they reach construction.
    Test: this assertion.
    """
    def fake_invoke_hook(hook_name, **kwargs):
        if hook_name == "pre_child_build":
            return [{"model": "deepseek/deepseek-v4-pro", "ephemeral_system_prompt": "You are a specialist."}]
        return []

    monkeypatch.setitem(
        sys.modules,
        "hermes_cli.plugins",
        SimpleNamespace(invoke_hook=fake_invoke_hook, has_hook=lambda n: True),
    )

    _build(parent_agent=fake_parent, toolsets=["terminal"])

    kw = _FakeAIAgent.last_kwargs
    assert kw["model"] == "deepseek/deepseek-v4-pro", kw["model"]
    assert kw["ephemeral_system_prompt"] == "You are a specialist.", kw["ephemeral_system_prompt"]


def test_hook_non_whitelisted_key_ignored(monkeypatch, fake_parent):
    """Keys outside the override whitelist are ignored (no attribute injection).

    Why: the seam must not become an arbitrary kwargs sink into AIAgent — that
    would be a footgun and a security surface. Only a known set of construction
    params may be shaped.
    What: hook returns a bogus key; assert it does NOT appear in AIAgent kwargs
    and construction still succeeds.
    Test: this assertion.
    """
    def fake_invoke_hook(hook_name, **kwargs):
        if hook_name == "pre_child_build":
            return [{"not_a_real_param": "danger", "model": "safe/model"}]
        return []

    monkeypatch.setitem(
        sys.modules,
        "hermes_cli.plugins",
        SimpleNamespace(invoke_hook=fake_invoke_hook, has_hook=lambda n: True),
    )

    _build(parent_agent=fake_parent, toolsets=["terminal"])

    kw = _FakeAIAgent.last_kwargs
    assert "not_a_real_param" not in kw, "non-whitelisted hook key must not reach AIAgent"
    assert kw["model"] == "safe/model", "whitelisted key alongside a bogus one must still apply"


def test_hook_exception_does_not_break_construction(monkeypatch, fake_parent):
    """A raising pre_child_build callback must not break child construction.

    Why: a misbehaving plugin must never take down delegation (same guarantee
    invoke_hook already gives). The seam wrapper degrades to baseline.
    What: invoke_hook raises; assert the child is still built at baseline.
    Test: this assertion.
    """
    def boom(*a, **k):
        raise RuntimeError("plugin blew up")

    monkeypatch.setitem(
        sys.modules,
        "hermes_cli.plugins",
        SimpleNamespace(invoke_hook=boom, has_hook=lambda n: True),
    )

    child = _build(parent_agent=fake_parent, toolsets=["terminal"])
    assert child is not None
    kw = _FakeAIAgent.last_kwargs
    assert kw["enabled_toolsets"] == ["terminal"], "baseline toolset preserved when hook raises"


def test_task_spec_threads_opaque_extras_to_hook(monkeypatch, fake_parent):
    """An opaque per-task field reaches the hook via task_spec.

    Why: the plugin needs the profile NAME at construction time, but core must
    stay profile-agnostic. Core forwards the raw task dict as read-only
    task_spec; the plugin reads its own key from it.
    What: pass task_spec={"profile": "ops", "goal": ...}; assert the hook saw
    it under params["task_spec"]["profile"].
    Test: this assertion.
    """
    seen: list[dict] = []

    def fake_invoke_hook(hook_name, **kwargs):
        if hook_name == "pre_child_build":
            seen.append(kwargs)
        return []

    monkeypatch.setitem(
        sys.modules,
        "hermes_cli.plugins",
        SimpleNamespace(invoke_hook=fake_invoke_hook, has_hook=lambda n: True),
    )

    _build(parent_agent=fake_parent, toolsets=["terminal"], task_spec={"profile": "ops", "goal": "do the thing"})

    assert seen, "hook must fire"
    assert seen[0]["task_spec"].get("profile") == "ops", seen[0]["task_spec"]


def test_delegate_task_single_goal_folds_extras_into_task_spec(monkeypatch, fake_parent):
    """delegate_task(goal=..., profile=...) threads profile into task_spec end-to-end.

    Why: proves the FULL path a plugin relies on — an injected top-level
    ``profile`` arg on the delegate_task call survives into the single-goal
    task dict and reaches pre_child_build as task_spec["profile"], WITHOUT core
    having any ``profile`` parameter.
    What: stub the heavy child-run + config machinery, call delegate_task with
    a goal and an opaque ``profile`` extra, assert the hook saw it.
    Test: this assertion.
    """
    seen: list[dict] = []

    def fake_invoke_hook(hook_name, **kwargs):
        if hook_name == "pre_child_build":
            seen.append(kwargs)
        return []

    monkeypatch.setitem(
        sys.modules,
        "hermes_cli.plugins",
        SimpleNamespace(invoke_hook=fake_invoke_hook, has_hook=lambda n: True),
    )
    # Neutralise the heavy bits so we only exercise build-time threading:
    #  - credentials resolve to inherit-from-parent
    #  - the child "run" is a no-op returning a trivial result
    monkeypatch.setattr(
        dt,
        "_resolve_delegation_credentials",
        lambda *a, **k: {
            "model": None,
            "provider": None,
            "base_url": None,
            "api_key": None,
            "api_mode": None,
            "command": None,
            "args": None,
        },
        raising=False,
    )
    monkeypatch.setattr(dt, "_run_single_child", lambda *a, **k: {"task_index": 0, "result": "ok"}, raising=False)

    dt.delegate_task(goal="do the thing", parent_agent=fake_parent, profile="ops")

    assert seen, "pre_child_build must fire during delegate_task"
    assert seen[0]["task_spec"].get("profile") == "ops", (
        f"top-level profile extra must reach task_spec, got {seen[0]['task_spec']!r}"
    )
