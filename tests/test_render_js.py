"""web/render.js, run under Node: the page's markdown and interactive lines."""

import json
import shutil
import subprocess

import pytest

from duet.config import ROOT

NODE = shutil.which("node")


def render(src: str) -> str:
    script = (f"import {{ renderShow }} from {json.dumps(str(ROOT / 'web' / 'render.js'))};"
              f"process.stdout.write(renderShow({json.dumps(src)}));")
    return subprocess.run([NODE, "--input-type=module", "-e", script], capture_output=True, text=True, check=True).stdout


pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")


def test_choices_at_the_end_of_a_sentence_become_buttons():
    html = render("Can you take any cards right now? [[choices: All cards | Some | None]]")
    assert "[[" not in html
    assert "<p>Can you take any cards right now?</p>" in html
    assert html.count('data-choice="') == 3


def test_a_component_on_its_own_line_still_works():
    assert 'class="linkcard" href="https://example.com"' in render("Here:\n[[link: https://example.com | Guide]]")


def test_a_component_still_streaming_shows_nothing_yet():
    assert render("Which one? [[choi") == "<p>Which one?</p>"


def test_text_is_escaped():
    assert "<script>" not in render("<script>x</script> [[choices: <b>a</b> | b]]")
