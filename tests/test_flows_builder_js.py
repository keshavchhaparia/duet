"""The flow builder's page (web/builder/): every module parses, every import names a real export, and no
module writes markup from strings (agent data must reach the page as text)."""

import json
import re
import shutil
import subprocess

import pytest

from duet.config import ROOT

NODE = shutil.which("node")
BUILDER = ROOT / "web" / "builder"
MODULES = sorted(BUILDER.glob("*.js"))
# main.js starts the page on import, which needs a browser; it is checked for syntax and by its imports.
NEEDS_A_PAGE = {"main.js"}

pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")


def test_there_are_modules():
    assert {"api.js", "canvas.js", "dom.js", "main.js", "state.js"} <= {m.name for m in MODULES}


@pytest.mark.parametrize("module", MODULES, ids=lambda p: p.name)
def test_module_parses(module):
    subprocess.run([NODE, "--check", str(module)], check=True, capture_output=True)


@pytest.mark.parametrize("module", [m for m in MODULES if m.name not in NEEDS_A_PAGE], ids=lambda p: p.name)
def test_module_links(module):
    """Importing a module links its whole import graph: a missing export fails here."""
    script = f"await import({json.dumps(module.as_uri())});"
    subprocess.run([NODE, "--input-type=module", "-e", script], check=True, capture_output=True)


def test_main_imports_only_what_exists():
    """main.js stops at its first DOM call, after linking: a link error is a SyntaxError, a DOM one is not."""
    script = (f"try {{ await import({json.dumps((BUILDER / 'main.js').as_uri())}); }} "
              "catch (e) { if (e instanceof SyntaxError) throw e; }")
    subprocess.run([NODE, "--input-type=module", "-e", script], check=True, capture_output=True)


@pytest.mark.parametrize("module", MODULES, ids=lambda p: p.name)
def test_no_markup_from_strings(module):
    assert not re.search(r"\.(innerHTML|outerHTML)\s*=|insertAdjacentHTML", module.read_text())


def test_the_page_loads_the_entry_module_and_stylesheet():
    html = (BUILDER / "index.html").read_text()
    assert '<script type="module" src="/static/builder/main.js">' in html
    assert 'href="/static/builder/builder.css"' in html
