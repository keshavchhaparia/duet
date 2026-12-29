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


def test_an_agent_needs_attention_only_after_a_finished_run_below_the_good_rate():
    """The home page lists these first and marks them (redesign, 2026-12-14): an untested agent or one whose run
    is still going is not flagged, nor one at or above the good pass rate."""
    script = f"""
const {{ needsAttention }} = await import({json.dumps((BUILDER / 'pilot_home.js').as_uri())});
const cases = [
  [{{}}, false],
  [{{ latest_run: {{ conversations: 12, status: "running", pass_rate: 0.1 }} }}, false],
  [{{ latest_run: {{ conversations: 12, status: "done", pass_rate: 0.75 }} }}, true],
  [{{ latest_run: {{ conversations: 12, status: "done", pass_rate: 0.8 }} }}, false],
];
for (const [agent, want] of cases) if (needsAttention(agent) !== want) throw new Error(JSON.stringify(agent));
"""
    subprocess.run([NODE, "--input-type=module", "-e", script], check=True, capture_output=True)


def run_js(script: str) -> None:
    done = subprocess.run([NODE, "--input-type=module", "-e", script], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_each_problem_of_a_prompt_agent_shows_in_its_part_of_the_form():
    """The form files the server's sentences by how they start (prompt_form.js), so these are the server's own."""
    from duet.flows.agents import load_agent
    from duet.flows.flow_config import ConfigError
    broken = {"prompt": {"prompt": ""}, "tools": {"tools": [{"id": "Bad id"}]},
              "endings": {"endings": [{"id": "", "type": "end"}]}, "details": {"details": [{"id": "Bad id"}]},
              "tests": {"tests": [{"id": "t", "expect": {"outcome": "nowhere"}}]}}
    pairs = []
    for part, change in broken.items():
        with pytest.raises(ConfigError) as caught:
            load_agent({"kind": "prompt", "id": "p", "name": "P", "prompt": "Hi.", **change})
        pairs += [[e, part] for e in caught.value.errors]
    run_js(f"""
const {{ partOf }} = await import({json.dumps((BUILDER / 'prompt_form.js').as_uri())});
for (const [error, part] of {json.dumps(pairs)}) if (partOf(error) !== part) throw new Error(`${{error}} -> ${{partOf(error)}}`);
""")


def test_a_prompt_agent_is_opened_without_steps_and_with_an_ending():
    run_js(f"""
const {{ endings, isPrompt, normalize, state }} = await import({json.dumps((BUILDER / 'state.js').as_uri())});
state.defaults = {{ prompt_agent: {{ endings: [{{ id: "end_call", type: "end" }}] }} }};
state.flow = normalize({{ kind: "prompt", id: "p", prompt: "Hi." }});
if (!isPrompt() || "nodes" in state.flow || !Array.isArray(state.flow.tools)) throw new Error(JSON.stringify(state.flow));
if (endings()[0].id !== "end_call") throw new Error("no ending");
state.flow.endings[0].id = "changed";
if (state.defaults.prompt_agent.endings[0].id !== "end_call") throw new Error("the default was changed");
""")


def test_a_tools_problems_are_found_by_its_id_or_by_its_place():
    """A tool with a problem opens in the form (prompt_tools.js); the sentences are the server's own."""
    from duet.flows.agents import load_agent
    from duet.flows.flow_config import ConfigError
    good = {"id": "find", "description": "Finds.", "url": "https://shop.example/f"}
    tools = [good, {**good, "id": "", "url": ""}, {**good, "id": "book", "question": "Shall I book {{day}}?"}]
    errors = []
    for some in (tools, tools[::2]):      # what a tool is sent is checked once every tool has an id
        with pytest.raises(ConfigError) as caught:
            load_agent({"kind": "prompt", "id": "p", "name": "P", "prompt": "Hi.", "tools": some})
        errors += caught.value.errors
    run_js(f"""
const {{ toolProblems }} = await import({json.dumps((BUILDER / 'prompt_tools.js').as_uri())});
const tools = {json.dumps(tools)}, errors = {json.dumps(errors)};
const found = tools.map((t, i) => toolProblems(tools, i, errors));
if (found[0].length || !found[1].length || found[2].length !== 1 || !found[2][0].includes("day")) throw new Error(JSON.stringify([errors, found]));
""")


def test_the_question_shown_for_a_tool_is_the_one_the_agent_asks():
    from duet.flows.asking import wording
    from duet.flows.flow_config import DEFAULTS
    tools = [{"id": "book_repair", "question": "", "parameters": {"day": "x", "bike_size": "y"}}, {"id": "cancel_it", "question": "", "parameters": {}}]
    asked = [wording(t, {p: f"{{{{{p}}}}}" for p in t["parameters"]}, DEFAULTS["flow"]["rules"]["ask_first"]) for t in tools]
    run_js(f"""
const {{ questionFor }} = await import({json.dumps((BUILDER / 'global_panel.js').as_uri())});
const {{ state }} = await import({json.dumps((BUILDER / 'state.js').as_uri())});
state.defaults = {json.dumps({"flow": DEFAULTS["flow"]})}; state.flow = {{}};
const shown = {json.dumps(tools)}.map(questionFor);
if (JSON.stringify(shown) !== JSON.stringify({json.dumps(asked)})) throw new Error(JSON.stringify(shown));
""")
