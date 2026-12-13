"""The add pipeline is LLM-free by construction.

add() stages data and never calls the LLM itself (the media loaders guard the
one exception at the point of use -- see test_media_loaders_require_llm.py),
so it validates the provider config with ``needs_llm=False`` and its tasks are
declared LLM-free. Whether a run needs an LLM is decided by remember() and
cognify() from their real task lists.
"""

import importlib
import inspect

# The module, not the function: the package re-exports add() under the module's
# name, and add() leaves its preflight to a helper of the same module.
add_module = importlib.import_module("cognee.api.v1.add.add")


def test_add_never_asks_for_the_llm():
    """No LLM probe and no extractor resolution in add(): both belong to cognify()."""
    source = inspect.getsource(add_module)

    assert "validate_provider_config(needs_llm=False)" in source
    assert "needs_llm=True" not in source
    assert "resolve_extractor" not in source
