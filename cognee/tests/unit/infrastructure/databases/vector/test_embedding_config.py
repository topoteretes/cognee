"""Tests for embedding-dimension auto-derivation in EmbeddingConfig."""

import importlib
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from cognee.infrastructure.databases.vector.embeddings.config import (
    EmbeddingConfig,
    _resolve_embedding_dimensions,
)


def test_resolve_openai_text_embedding_3_large():
    # Default cognee config — must keep mapping to 3072 for back-compat.
    assert _resolve_embedding_dimensions("openai", "openai/text-embedding-3-large") == 3072


def test_resolve_openai_text_embedding_3_small():
    # Bare model names are accepted too.
    assert _resolve_embedding_dimensions("openai", "text-embedding-3-small") == 1536


def test_resolve_unknown_model_returns_none():
    # Models not in any registry should signal "unknown" rather than guessing.
    dim = _resolve_embedding_dimensions("openai", "no-such-embedder-xyzzy")
    assert dim is None


def test_resolve_returns_none_for_missing_inputs():
    assert _resolve_embedding_dimensions(None, None) is None
    assert _resolve_embedding_dimensions("openai", None) is None
    assert _resolve_embedding_dimensions("", "model") is None


def test_resolve_fastembed_uses_registry():
    # A registry of our own, to verify that both the `dim` and the `embed_dim`
    # variant are read. The sizes are not the real models', so only it can answer.
    from cognee.infrastructure.databases.vector.embeddings import fastembed_models

    def text_models():
        return [
            {"model": "BAAI/bge-small-en-v1.5", "dim": 11},
            {"model": "BAAI/bge-large-en-v1.5", "embed_dim": 13},
        ]

    # The lookup is cached per (provider, model); clear it so the fake registry answers.
    _resolve_embedding_dimensions.cache_clear()
    with patch.object(fastembed_models, "fastembed_text_models", text_models):
        assert _resolve_embedding_dimensions("fastembed", "BAAI/bge-small-en-v1.5") == 11
        assert _resolve_embedding_dimensions("fastembed", "BAAI/bge-large-en-v1.5") == 13
    # Drop the fake registry's answers so later lookups read the real one.
    _resolve_embedding_dimensions.cache_clear()


def test_resolve_dimensions_reads_the_registry_once_per_model():
    """Every embedding-engine lookup resolves the dimensions; the registry scan runs once."""
    from cognee.infrastructure.databases.vector.embeddings import fastembed_models

    calls = []

    def text_models():
        calls.append(1)
        return [{"model": "BAAI/bge-small-en-v1.5", "dim": 384}]

    _resolve_embedding_dimensions.cache_clear()
    with patch.object(fastembed_models, "fastembed_text_models", text_models):
        for _ in range(3):
            assert _resolve_embedding_dimensions("fastembed", "BAAI/bge-small-en-v1.5") == 384
    _resolve_embedding_dimensions.cache_clear()

    assert len(calls) == 1


def test_registering_the_local_default_again_is_harmless():
    """fastembed refuses a name it already has: a module loaded twice, or a fastembed
    release that lists the model itself."""
    import importlib

    from cognee.infrastructure.databases.vector.embeddings import fastembed_models

    importlib.reload(fastembed_models)

    names = [model["model"] for model in fastembed_models.fastembed_text_models()]
    assert names.count(fastembed_models.PPLX_EMBED_MODEL) == 1


def test_the_local_default_is_a_model_fastembed_can_load():
    """pplx-embed is not in fastembed's own list; cognee registers it."""
    from cognee.infrastructure.databases.vector.embeddings.config import (
        DEFAULT_LOCAL_EMBEDDING_MODEL,
        DEFAULT_LOCAL_EMBEDDING_PROVIDER,
    )
    from cognee.infrastructure.databases.vector.embeddings.fastembed_models import (
        fastembed_text_models,
    )
    from cognee.infrastructure.databases.vector.embeddings.FastembedEmbeddingEngine import (
        fastembed_model_cached,
    )

    described = [m for m in fastembed_text_models() if m["model"] == DEFAULT_LOCAL_EMBEDDING_MODEL]
    assert len(described) == 1
    assert described[0]["sources"]["hf"] == DEFAULT_LOCAL_EMBEDDING_MODEL
    assert described[0]["model_file"] == "onnx/model_quantized.onnx"

    _resolve_embedding_dimensions.cache_clear()
    assert (
        _resolve_embedding_dimensions(
            DEFAULT_LOCAL_EMBEDDING_PROVIDER, DEFAULT_LOCAL_EMBEDDING_MODEL
        )
        == 1024
    )
    # The download notice names the size before the 0.7 GB download starts.
    _cached, _cache_dir, size_hint = fastembed_model_cached(DEFAULT_LOCAL_EMBEDDING_MODEL)
    assert size_hint == "about 710 MB"


def _clear_embedding_env(monkeypatch):
    # CI workflows set EMBEDDING_* env vars (see .github/workflows/basic_tests.yml),
    # and pydantic-settings reads them at construction time — bypassing the
    # class defaults and the auto-resolve path we want to test here.
    for var in ("EMBEDDING_PROVIDER", "EMBEDDING_MODEL", "EMBEDDING_DIMENSIONS"):
        monkeypatch.delenv(var, raising=False)


def test_config_auto_resolves_when_dimensions_unset(monkeypatch):
    # Default config should still produce 3072 (the OpenAI default model).
    _clear_embedding_env(monkeypatch)
    cfg = EmbeddingConfig(_env_file=None)
    assert cfg.embedding_dimensions == 3072


def test_config_honors_explicit_dimensions(monkeypatch):
    # Explicit override must win over auto-resolution.
    _clear_embedding_env(monkeypatch)
    cfg = EmbeddingConfig(
        _env_file=None,
        embedding_provider="fastembed",
        embedding_model="BAAI/bge-small-en-v1.5",
        embedding_dimensions=384,
    )
    assert cfg.embedding_dimensions == 384


def test_config_falls_back_when_unresolvable(monkeypatch):
    # Unknown model + unset dimensions falls back to 3072 with a warning,
    # so existing setups don't crash at import time.
    _clear_embedding_env(monkeypatch)
    cfg = EmbeddingConfig(
        _env_file=None,
        embedding_provider="openai",
        embedding_model="totally-fake-embedder-zzz",
        embedding_dimensions=None,
    )
    assert cfg.embedding_dimensions == 3072


# ---- Keyless default: no embedding setting + no usable LLM key -> fastembed ----


def _llm(api_key):
    from types import SimpleNamespace

    return SimpleNamespace(
        llm_provider="openai", llm_api_key=api_key, llm_azure_use_managed_identity=False
    )


def _default_embeddings(monkeypatch, **overrides):
    _clear_embedding_env(monkeypatch)
    for var in ("EMBEDDING_API_KEY", "EMBEDDING_ENDPOINT", "EMBEDDING_API_BASE"):
        monkeypatch.delenv(var, raising=False)
    # CI disables the preflight (COGNEE_SKIP_CONNECTION_TEST), which also
    # disables the keyless rerouting under test here.
    for var in ("COGNEE_SKIP_PREFLIGHT", "COGNEE_SKIP_CONNECTION_TEST", "MOCK_EMBEDDING"):
        monkeypatch.delenv(var, raising=False)
    return EmbeddingConfig(_env_file=None, **overrides)


def test_disabled_preflight_keeps_the_configured_embedder_without_llm_key(monkeypatch):
    """Mocked / deliberately partial config (CI) is honoured, never rerouted."""
    from cognee.infrastructure.databases.vector.embeddings.config import (
        resolve_embedding_defaults,
    )

    config = _default_embeddings(monkeypatch)
    monkeypatch.setenv("MOCK_EMBEDDING", "true")

    assert resolve_embedding_defaults(config, _llm(api_key=None)) == (
        "openai",
        "openai/text-embedding-3-large",
        3072,
    )


def test_unconfigured_embeddings_without_llm_key_resolve_to_local_fastembed(monkeypatch):
    """The vector size comes from fastembed's registry for the default model, not a constant."""
    from cognee.infrastructure.databases.vector.embeddings import config as config_module
    from cognee.infrastructure.databases.vector.embeddings.config import (
        DEFAULT_LOCAL_EMBEDDING_MODEL,
        resolve_embedding_defaults,
    )

    config = _default_embeddings(monkeypatch)
    with patch.object(config_module, "_resolve_embedding_dimensions", return_value=384) as lookup:
        resolved = resolve_embedding_defaults(config, _llm(api_key=None))

    lookup.assert_called_once_with("fastembed", DEFAULT_LOCAL_EMBEDDING_MODEL)
    assert resolved == ("fastembed", DEFAULT_LOCAL_EMBEDDING_MODEL, 384)
    # The config object itself is left as configured.
    assert config.embedding_provider == "openai"


def test_keyless_embeddings_without_fastembed_installed_fail_with_install_hint(monkeypatch):
    from cognee.infrastructure.databases.vector.embeddings import config as config_module
    from cognee.infrastructure.databases.vector.embeddings.config import (
        KeylessEmbedderNotInstalledError,
        resolve_embedding_defaults,
    )

    config = _default_embeddings(monkeypatch)
    with (
        patch.object(config_module, "_resolve_embedding_dimensions", return_value=None),
        pytest.raises(KeylessEmbedderNotInstalledError, match="pip install fastembed"),
    ):
        resolve_embedding_defaults(config, _llm(api_key=None))


def test_unconfigured_embeddings_with_llm_key_keep_the_openai_default(monkeypatch):
    from cognee.infrastructure.databases.vector.embeddings.config import (
        resolve_embedding_defaults,
    )

    config = _default_embeddings(monkeypatch)

    assert resolve_embedding_defaults(config, _llm(api_key="sk-test")) == (
        "openai",
        "openai/text-embedding-3-large",
        3072,
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"embedding_provider": "ollama", "embedding_model": "nomic-embed-text"},
        {"embedding_model": "openai/text-embedding-3-small"},
        {"embedding_api_key": "sk-embed"},
        {"embedding_endpoint": "http://localhost:11434/api/embed"},
    ],
)
def test_any_configured_embedding_setting_is_honoured_without_llm_key(monkeypatch, overrides):
    from cognee.infrastructure.databases.vector.embeddings.config import (
        embedding_settings_configured,
        resolve_embedding_defaults,
    )

    config = _default_embeddings(monkeypatch, **overrides)

    assert embedding_settings_configured(config) is True
    assert resolve_embedding_defaults(config, _llm(api_key=None)) == (
        config.embedding_provider,
        config.embedding_model,
        config.embedding_dimensions,
    )


def test_engine_factory_uses_the_resolved_defaults(monkeypatch):
    import importlib

    # The package re-exports the function under the module's name, so the
    # module itself has to be imported by path to patch its collaborators.
    factory = importlib.import_module(
        "cognee.infrastructure.databases.vector.embeddings.get_embedding_engine"
    )

    config = _default_embeddings(monkeypatch)
    captured = {}

    def fake_create(provider, model, dimensions, max_completion_tokens, *args, **kwargs):
        captured.update(
            provider=provider,
            model=model,
            dimensions=dimensions,
            max_completion_tokens=max_completion_tokens,
        )
        return object()

    monkeypatch.setattr(factory, "get_embedding_context_config", lambda: config)
    monkeypatch.setattr(factory, "get_llm_context_config", lambda: _llm(api_key=None))
    monkeypatch.setattr(factory, "create_embedding_engine", fake_create)

    factory.get_embedding_engine()

    assert captured == {
        "provider": "fastembed",
        "model": "perplexity-ai/pplx-embed-v1-0.6b",
        "dimensions": 1024,
        # The model reads 32,000 tokens; local chunks stay at 512.
        "max_completion_tokens": 512,
    }

    # EMBEDDING_MAX_COMPLETION_TOKENS is the caller's cap for the local default too.
    config = _default_embeddings(monkeypatch, embedding_max_completion_tokens=2048)
    factory.get_embedding_engine()
    assert captured["model"] == "perplexity-ai/pplx-embed-v1-0.6b"
    assert captured["max_completion_tokens"] == 2048

    # The cap is the model's, also when the model is named in the settings.
    config = _default_embeddings(
        monkeypatch,
        embedding_provider="fastembed",
        embedding_model="perplexity-ai/pplx-embed-v1-0.6b",
    )
    factory.get_embedding_engine()
    assert captured["max_completion_tokens"] == 512

    # Another model has no cap but its own.
    config = _default_embeddings(
        monkeypatch, embedding_provider="fastembed", embedding_model="BAAI/bge-small-en-v1.5"
    )
    factory.get_embedding_engine()
    assert captured["model"] == "BAAI/bge-small-en-v1.5"
    assert captured["max_completion_tokens"] is None


# ---- EMBEDDING_API_BASE alias (SDK-539 / issue #4871) ----


def _fresh_config(monkeypatch, **env):
    """Build EmbeddingConfig from a controlled environment (no .env leakage
    for the two endpoint vars)."""
    from cognee.infrastructure.databases.vector.embeddings.config import EmbeddingConfig

    for var in ("EMBEDDING_ENDPOINT", "EMBEDDING_API_BASE"):
        monkeypatch.delenv(var, raising=False)
    for var, value in env.items():
        monkeypatch.setenv(var, value)
    return EmbeddingConfig(_env_file=None)


def test_embedding_api_base_alone_populates_endpoint(monkeypatch):
    """The exact repro from issue #4871: API_BASE set, ENDPOINT not."""
    config = _fresh_config(monkeypatch, EMBEDDING_API_BASE="https://api.siliconflow.cn/v1")
    assert config.embedding_endpoint == "https://api.siliconflow.cn/v1"


def test_embedding_endpoint_wins_over_api_base(monkeypatch):
    config = _fresh_config(
        monkeypatch,
        EMBEDDING_ENDPOINT="https://endpoint.example/v1",
        EMBEDDING_API_BASE="https://api-base.example/v1",
    )
    assert config.embedding_endpoint == "https://endpoint.example/v1"


def test_embedding_endpoint_env_still_works_alone(monkeypatch):
    config = _fresh_config(monkeypatch, EMBEDDING_ENDPOINT="https://endpoint.example/v1")
    assert config.embedding_endpoint == "https://endpoint.example/v1"


def test_programmatic_field_name_construction_still_works(monkeypatch):
    from cognee.infrastructure.databases.vector.embeddings.config import EmbeddingConfig

    for var in ("EMBEDDING_ENDPOINT", "EMBEDDING_API_BASE"):
        monkeypatch.delenv(var, raising=False)
    config = EmbeddingConfig(_env_file=None, embedding_endpoint="https://kwarg.example/v1")
    assert config.embedding_endpoint == "https://kwarg.example/v1"


@pytest.mark.parametrize("provider", [None, "openai", "local"])
@pytest.mark.parametrize("batch_size, expected", [(None, 32), (0, 32), (64, 64)])
def test_batch_size_default_does_not_require_a_provider(provider, batch_size, expected):
    config = EmbeddingConfig(
        _env_file=None,
        embedding_provider=provider,
        embedding_dimensions=3,
        embedding_batch_size=batch_size,
    )
    assert config.embedding_batch_size == expected


def _cap(config) -> int:
    """The request cap in force, with an LLM key so the configured provider is used."""
    from cognee.infrastructure.databases.vector.embeddings.config import (
        effective_max_concurrent_requests,
    )

    return effective_max_concurrent_requests(config, _llm(api_key="sk-test"))


def test_max_concurrent_requests_defaults_to_128(monkeypatch):
    for var in ("EMBEDDING_MAX_CONCURRENT_REQUESTS", "EMBEDDING_MAX_CONCURRENT_DATA_POINTS"):
        monkeypatch.delenv(var, raising=False)
    config = EmbeddingConfig(_env_file=None, embedding_dimensions=3)
    assert _cap(config) == 128
    # Only an explicit value is stored; the default is worked out per request.
    assert config.to_dict()["embedding_max_concurrent_requests"] is None


def test_max_concurrent_requests_reads_the_environment(monkeypatch):
    monkeypatch.setenv("EMBEDDING_MAX_CONCURRENT_REQUESTS", "7")
    config = EmbeddingConfig(_env_file=None, embedding_dimensions=3)
    assert config.embedding_max_concurrent_requests == 7


@pytest.mark.parametrize(
    "provider, model, endpoint, rate, cap",
    [
        ("openai", "openai/text-embedding-3-large", None, 60, 128),
        ("ollama", "nomic-embed-text:latest", None, 60, 4),
        ("custom", "lm_studio/nomic-embed-text", None, 60, 4),
        ("fastembed", "BAAI/bge-small-en-v1.5", None, 60, 4),
        ("openai", "openai/nomic-ai/nomic-embed-text-v1.5", "http://tei:80/v1", 60, 128),
        ("openai_compatible", "nomic-ai/nomic-embed-text-v1.5", "http://tei:80/v1", 60, 16),
        ("openai", "azure/text-embedding-3-large", "https://x.openai.azure.com", 60, 128),
    ],
)
def test_rate_and_cap_defaults_by_provider_kind(monkeypatch, provider, model, endpoint, rate, cap):
    for var in (
        "EMBEDDING_RATE_LIMIT_REQUESTS",
        "EMBEDDING_MAX_CONCURRENT_REQUESTS",
        "EMBEDDING_MAX_CONCURRENT_DATA_POINTS",
        "EMBEDDING_ENDPOINT",
        "EMBEDDING_API_BASE",
    ):
        monkeypatch.delenv(var, raising=False)
    config = EmbeddingConfig(
        _env_file=None,
        embedding_provider=provider,
        embedding_model=model,
        embedding_endpoint=endpoint,
        embedding_dimensions=3,
    )
    assert config.embedding_rate_limit_requests == rate
    assert _cap(config) == cap


def test_explicit_rate_and_cap_win_on_a_local_server(monkeypatch):
    monkeypatch.setenv("EMBEDDING_RATE_LIMIT_REQUESTS", "500")
    monkeypatch.setenv("EMBEDDING_MAX_CONCURRENT_REQUESTS", "16")
    config = EmbeddingConfig(_env_file=None, embedding_provider="ollama", embedding_dimensions=3)
    assert config.embedding_rate_limit_requests == 500
    assert config.embedding_max_concurrent_requests == 16


def _old_setting_config(monkeypatch, data_points, batch_size, write_batch_size=128, **fields):
    """A config with the old data-point setting, a batch size and a vector write size."""
    from cognee.infrastructure.databases.vector.config import get_vectordb_config

    monkeypatch.setattr(get_vectordb_config(), "vector_write_batch_size", write_batch_size)
    monkeypatch.delenv("EMBEDDING_MAX_CONCURRENT_REQUESTS", raising=False)
    monkeypatch.setenv("EMBEDDING_MAX_CONCURRENT_DATA_POINTS", data_points)
    return EmbeddingConfig(
        _env_file=None, embedding_batch_size=batch_size, embedding_dimensions=3, **fields
    )


@pytest.mark.parametrize(
    "provider, data_points, cap",
    [
        ("ollama", "1000", 27),
        ("ollama", "2000", 55),
        ("openai", "1000", 27),
        # An explicit 150, the old default, counts too.
        ("ollama", "150", 4),
        ("openai", "150", 4),
    ],
)
def test_old_data_points_setting_means_data_points_in_flight(
    monkeypatch, provider, data_points, cap
):
    config = _old_setting_config(monkeypatch, data_points, 36, embedding_provider=provider)
    assert _cap(config) == cap


def test_a_write_batch_smaller_than_a_request_sets_the_request_size(monkeypatch):
    config = _old_setting_config(
        monkeypatch, "1000", 64, write_batch_size=50, embedding_provider="openai"
    )
    assert _cap(config) == 20


def test_a_value_smaller_than_one_request_still_allows_one(monkeypatch):
    config = _old_setting_config(monkeypatch, "10", 36, embedding_provider="openai")
    assert _cap(config) == 1


def test_explicit_cap_wins_over_the_old_data_points_setting(monkeypatch):
    monkeypatch.setenv("EMBEDDING_MAX_CONCURRENT_DATA_POINTS", "300")
    monkeypatch.setenv("EMBEDDING_MAX_CONCURRENT_REQUESTS", "5")
    config = EmbeddingConfig(_env_file=None, embedding_provider="ollama", embedding_dimensions=3)
    assert _cap(config) == 5


def test_negative_cap_is_refused(monkeypatch):
    monkeypatch.setenv("EMBEDDING_MAX_CONCURRENT_REQUESTS", "-1")
    with pytest.raises(ValidationError):
        EmbeddingConfig(_env_file=None, embedding_dimensions=3)


@pytest.fixture
def api_embedding_config(monkeypatch):
    """A fresh config behind cognee.config.set_embedding_config, for Ollama (cap 4)."""
    for var in ("EMBEDDING_MAX_CONCURRENT_REQUESTS", "EMBEDDING_MAX_CONCURRENT_DATA_POINTS"):
        monkeypatch.delenv(var, raising=False)
    fresh = EmbeddingConfig(_env_file=None, embedding_provider="ollama", embedding_dimensions=3)
    # The package exports a `config` class under the module's own name, so patch the
    # module object itself.
    api_config_module = importlib.import_module("cognee.api.v1.config.config")
    monkeypatch.setattr(api_config_module, "get_embedding_config", lambda: fresh)
    return fresh


def test_config_api_accepts_zero_as_no_cap(api_embedding_config):
    from cognee.api.v1.config.config import config

    config.set_embedding_config({"embedding_max_concurrent_requests": 0})
    assert api_embedding_config.embedding_max_concurrent_requests == 0


def test_config_api_refuses_a_negative_cap(api_embedding_config):
    from cognee.api.v1.config.config import config

    with pytest.raises(ValueError, match="embedding_max_concurrent_requests"):
        config.set_embedding_config({"embedding_max_concurrent_requests": -1})
    assert _cap(api_embedding_config) == 4


def test_config_api_translates_the_old_data_points_setting(api_embedding_config, monkeypatch):
    from cognee.api.v1.config.config import config
    from cognee.infrastructure.databases.vector.config import get_vectordb_config

    monkeypatch.setattr(get_vectordb_config(), "vector_write_batch_size", 128)
    config.set_embedding_config({"embedding_max_concurrent_data_points": 75})
    # 75 data points in requests of the default 32 texts.
    assert _cap(api_embedding_config) == 2


def test_config_api_counts_an_explicit_old_default(api_embedding_config, monkeypatch):
    from cognee.api.v1.config.config import config
    from cognee.infrastructure.databases.vector.config import get_vectordb_config

    monkeypatch.setattr(get_vectordb_config(), "vector_write_batch_size", 128)
    api_embedding_config.embedding_provider = "openai"
    config.set_embedding_config({"embedding_max_concurrent_data_points": 150})
    # 150 // 32, not OpenAI's default of 128.
    assert _cap(api_embedding_config) == 4


def test_config_api_keeps_an_explicit_cap_when_the_old_setting_comes_later(
    api_embedding_config,
):
    from cognee.api.v1.config.config import config

    config.set_embedding_config({"embedding_max_concurrent_requests": 9})
    config.set_embedding_config({"embedding_max_concurrent_data_points": 300})
    assert _cap(api_embedding_config) == 9


def test_a_provider_switched_through_the_config_api_gets_its_own_cap(api_embedding_config):
    from cognee.api.v1.config.config import config

    api_embedding_config.embedding_provider = "openai"
    assert _cap(api_embedding_config) == 128
    config.set_embedding_config({"embedding_provider": "ollama"})
    assert _cap(api_embedding_config) == 4


def test_the_keyless_local_embedder_gets_the_local_cap(monkeypatch):
    from cognee.infrastructure.databases.vector.embeddings.config import (
        effective_max_concurrent_requests,
    )

    monkeypatch.delenv("EMBEDDING_MAX_CONCURRENT_DATA_POINTS", raising=False)
    config = _default_embeddings(monkeypatch)
    assert effective_max_concurrent_requests(config, _llm(api_key=None)) == 4
