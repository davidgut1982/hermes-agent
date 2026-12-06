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


# ── MEDIUM-1: value validation on the override merge ─────────────────────────


def test_malformed_override_values_skipped_baseline_preserved(monkeypatch, fake_parent):
    """Malformed override VALUES are skipped; the child still builds from baseline.

    Why: AIAgent(...) is constructed OUTSIDE the hook's try/except, so a
    callback returning max_iterations="garbage", base_url=None, or
    enabled_toolsets="notalist" would crash delegation if merged blindly. Each
    whitelisted value must be validated/coerced; a bad one is dropped (baseline
    kept), construction proceeds.
    What: callback returns all-malformed values plus one VALID model; assert the
    child is built with the baseline toolsets/base_url/max_iterations and only
    the valid model override applied.
    Test: this assertion.
    """
    def fake_invoke_hook(hook_name, **kwargs):
        if hook_name == "pre_child_build":
            return [{
                "max_iterations": "garbage",
                "base_url": None,
                "enabled_toolsets": "notalist",
                "provider": 123,
                "model": "valid/model",  # the one good override
            }]
        return []

    monkeypatch.setitem(
        sys.modules,
        "hermes_cli.plugins",
        SimpleNamespace(invoke_hook=fake_invoke_hook, has_hook=lambda n: True),
    )

    child = _build(parent_agent=fake_parent, toolsets=["terminal"], max_iterations=25)
    assert child is not None, "delegation must still build the child despite malformed overrides"
    kw = _FakeAIAgent.last_kwargs
    # Baselines preserved (malformed overrides rejected):
    assert kw["enabled_toolsets"] == ["terminal"], kw["enabled_toolsets"]
    assert kw["base_url"] == "https://parent.example", kw["base_url"]
    assert kw["max_iterations"] == 25, kw["max_iterations"]
    assert kw["provider"] == "parent-provider", kw["provider"]
    # The single valid override applied:
    assert kw["model"] == "valid/model", kw["model"]


def test_int_like_string_max_iterations_coerced(monkeypatch, fake_parent):
    """A YAML-style int string for max_iterations is coerced to int, not rejected.

    Why: profiles often carry max_iterations as a YAML scalar that arrives as a
    string ("40"); the validator must coerce it so the budget applies.
    What: callback returns max_iterations="40"; assert the child got int 40.
    Test: this assertion.
    """
    def fake_invoke_hook(hook_name, **kwargs):
        if hook_name == "pre_child_build":
            return [{"max_iterations": "40"}]
        return []

    monkeypatch.setitem(
        sys.modules,
        "hermes_cli.plugins",
        SimpleNamespace(invoke_hook=fake_invoke_hook, has_hook=lambda n: True),
    )

    _build(parent_agent=fake_parent, toolsets=["terminal"], max_iterations=25)
    kw = _FakeAIAgent.last_kwargs
    assert kw["max_iterations"] == 40 and isinstance(kw["max_iterations"], int), kw["max_iterations"]


# ── MEDIUM-2: credential-pool resolves from POST-hook provider/base_url ───────


def test_override_reroutes_credential_pool_to_post_hook_endpoint(monkeypatch, fake_parent):
    """A provider/base_url override reroutes the credential pool consistently.

    Why: bug #7833 — the pool must be leased for the endpoint the child ACTUALLY
    connects to. If a plugin reroutes provider/base_url, resolving the pool from
    the parent's ORIGINAL endpoint pins the child to the wrong keys.
    What: record the args _resolve_child_credential_pool is called with; a
    callback overrides provider+base_url; assert the pool was resolved with the
    POST-hook (overridden) provider/base_url, matching what AIAgent connected to.
    Test: this assertion.
    """
    def fake_invoke_hook(hook_name, **kwargs):
        if hook_name == "pre_child_build":
            return [{"provider": "deepseek", "base_url": "https://deepseek.example"}]
        return []

    monkeypatch.setitem(
        sys.modules,
        "hermes_cli.plugins",
        SimpleNamespace(invoke_hook=fake_invoke_hook, has_hook=lambda n: True),
    )

    pool_calls: list = []

    def fake_pool(provider, parent_agent, base_url=None):
        pool_calls.append((provider, base_url))
        return None  # keep inherited creds; we only assert the routing inputs

    monkeypatch.setattr(dt, "_resolve_child_credential_pool", fake_pool, raising=True)

    _build(parent_agent=fake_parent, toolsets=["terminal"])

    kw = _FakeAIAgent.last_kwargs
    assert pool_calls, "_resolve_child_credential_pool must be called"
    called_provider, called_base_url = pool_calls[-1]
    # Pool resolution inputs MUST equal what the child connected with (post-hook):
    assert called_provider == "deepseek", called_provider
    assert called_base_url == "https://deepseek.example", called_base_url
    assert called_provider == kw["provider"], "pool provider must match connected provider"
    assert called_base_url == kw["base_url"], "pool base_url must match connected base_url"


def test_no_override_credential_pool_uses_baseline_endpoint(monkeypatch, fake_parent):
    """Without a provider/base_url override, pool resolves from baseline endpoint.

    Why: the MEDIUM-2 fix must not change behaviour when no reroute happens —
    the pool still keys on the (post-hook == baseline) provider/base_url.
    What: no-op hook; assert the pool was resolved with the parent's provider.
    Test: this assertion.
    """
    monkeypatch.setitem(
        sys.modules,
        "hermes_cli.plugins",
        SimpleNamespace(invoke_hook=lambda *a, **k: [], has_hook=lambda n: False),
    )
    pool_calls: list = []
    monkeypatch.setattr(
        dt,
        "_resolve_child_credential_pool",
        lambda provider, parent_agent, base_url=None: pool_calls.append((provider, base_url)) or None,
        raising=True,
    )

    _build(parent_agent=fake_parent, toolsets=["terminal"])
    assert pool_calls[-1] == ("parent-provider", "https://parent.example"), pool_calls


# ── MEDIUM-3: audit log on applied overrides ─────────────────────────────────


def test_applied_override_emits_audit_log(monkeypatch, fake_parent, caplog):
    """Applying overrides emits one audit logger.info naming changed keys + old->new.

    Why: operators must be able to attribute a rogue reroute to the hook.
    What: callback overrides provider+model+enabled_toolsets; assert a single
    INFO record names the task and includes old->new for provider/model.
    Test: this assertion.
    """
    import logging

    def fake_invoke_hook(hook_name, **kwargs):
        if hook_name == "pre_child_build":
            return [{
                "provider": "deepseek",
                "model": "deepseek/deepseek-v4-flash",
                "enabled_toolsets": ["mcp-cluster-ops"],
            }]
        return []

    monkeypatch.setitem(
        sys.modules,
        "hermes_cli.plugins",
        SimpleNamespace(invoke_hook=fake_invoke_hook, has_hook=lambda n: True),
    )

    with caplog.at_level(logging.INFO, logger=dt.logger.name):
        _build(parent_agent=fake_parent, toolsets=["terminal"])

    audit = [r.getMessage() for r in caplog.records if "pre_child_build: applied overrides" in r.getMessage()]
    assert len(audit) == 1, f"expected exactly one audit log, got {audit!r}"
    msg = audit[0]
    assert "provider" in msg and "parent-provider" in msg and "deepseek" in msg, msg
    assert "model" in msg and "deepseek/deepseek-v4-flash" in msg, msg
    assert "enabled_toolsets" in msg, msg


def test_no_override_no_audit_log(monkeypatch, fake_parent, caplog):
    """No applied overrides => no audit log (quiet baseline path).

    Why: the audit line must only appear when the hook actually changed
    something, so logs stay clean on the overwhelmingly common no-op path.
    What: no-op hook; assert no 'applied overrides' INFO record.
    Test: this assertion.
    """
    import logging

    monkeypatch.setitem(
        sys.modules,
        "hermes_cli.plugins",
        SimpleNamespace(invoke_hook=lambda *a, **k: [], has_hook=lambda n: False),
    )
    with caplog.at_level(logging.INFO, logger=dt.logger.name):
        _build(parent_agent=fake_parent, toolsets=["terminal"])
    assert not [r for r in caplog.records if "applied overrides" in r.getMessage()]


# ── LOW-1: task_spec passed as a copy (callback mutation isolated) ────────────


def test_task_spec_mutation_by_callback_is_isolated(monkeypatch, fake_parent):
    """A callback mutating task_spec cannot affect the caller's real task dict.

    Why: the hook receives task_spec; a buggy/hostile callback mutating it must
    not surprise later consumers of the original task dict (LOW-1).
    What: pass a real task dict; callback mutates params['task_spec']; assert the
    ORIGINAL dict is unchanged.
    Test: this assertion.
    """
    original = {"profile": "ops", "goal": "do the thing"}

    def fake_invoke_hook(hook_name, **kwargs):
        if hook_name == "pre_child_build":
            kwargs["task_spec"]["profile"] = "MUTATED"
            kwargs["task_spec"]["injected"] = True
        return []

    monkeypatch.setitem(
        sys.modules,
        "hermes_cli.plugins",
        SimpleNamespace(invoke_hook=fake_invoke_hook, has_hook=lambda n: True),
    )

    _build(parent_agent=fake_parent, toolsets=["terminal"], task_spec=original)

    assert original == {"profile": "ops", "goal": "do the thing"}, (
        f"callback mutation leaked into the caller's task dict: {original!r}"
    )
