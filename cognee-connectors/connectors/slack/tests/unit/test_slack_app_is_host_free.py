"""``cognee_connector_slack.app`` runs on any host, so nothing in it may import cognee or the
cognee host (``cognee_host``): a Cloud host installs the app without either.

Two checks, because each misses what the other sees: the import check runs every module in
a fresh interpreter where ``import cognee`` fails, and the source check reads every import
statement, including those inside a function that an import never runs.
"""

import ast
import subprocess
import sys
from pathlib import Path

import cognee_connector_slack.app as app_package

APP_DIR = Path(app_package.__file__).parent
_FORBIDDEN = ("cognee", "cognee_connector_slack.cognee_host")


def _imported_names(tree: ast.AST) -> list[str]:
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.append(node.module)
            names += [f"{node.module}.{alias.name}" for alias in node.names]
    return names


def _forbidden(name: str) -> bool:
    return any(name == root or name.startswith(f"{root}.") for root in _FORBIDDEN)


def test_no_module_of_the_app_names_cognee_or_the_cognee_host_in_an_import():
    found = {
        f"{path.name}: {name}"
        for path in sorted(APP_DIR.glob("*.py"))
        for name in _imported_names(ast.parse(path.read_text(), filename=str(path)))
        if _forbidden(name)
    }

    assert not found, sorted(found)


def test_every_module_of_the_app_imports_with_cognee_absent():
    # sys.modules["cognee"] = None makes every `import cognee...` raise, installed or not.
    script = (
        "import importlib, pkgutil, sys\n"
        "sys.modules['cognee'] = None\n"
        "import cognee_connector_slack.app as app\n"
        "for info in pkgutil.iter_modules(app.__path__, 'cognee_connector_slack.app.'):\n"
        "    importlib.import_module(info.name)\n"
        "assert not any(name == 'cognee_connector_slack.cognee_host' "
        "or name.startswith('cognee_connector_slack.cognee_host.') for name in sys.modules)\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )

    assert result.returncode == 0, result.stderr


def test_the_source_check_catches_a_cognee_import_inside_a_function():
    """The check above is not vacuous: a lazy import in a function body is found."""
    tree = ast.parse(
        "def f():\n    from cognee.modules.users.methods import get_user\n"
        "    from cognee_connector_slack.cognee_host import host\n"
    )

    assert [name for name in _imported_names(tree) if _forbidden(name)] == [
        "cognee.modules.users.methods",
        "cognee.modules.users.methods.get_user",
        "cognee_connector_slack.cognee_host",
        "cognee_connector_slack.cognee_host.host",
    ]
