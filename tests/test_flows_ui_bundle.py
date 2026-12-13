"""The chat components' committed bundle (web/vendor/duet-ui.js, built from ui/): it loads, and it exports
what web/flows-components.js imports from it. A missing or broken rebuild fails here, not in a chat."""

import json
import re
import shutil
import subprocess

import pytest

from duet.config import ROOT

NODE = shutil.which("node")
BUNDLE = ROOT / "web" / "vendor" / "duet-ui.js"
CALLER = ROOT / "web" / "flows-components.js"

pytestmark = pytest.mark.skipif(NODE is None, reason="needs node")


def test_the_bundle_exports_what_the_page_imports():
    wanted = re.search(r'import \{([^}]*)\} from "/static/vendor/duet-ui\.js"', CALLER.read_text()).group(1)
    names = sorted(n.strip() for n in wanted.split(","))
    script = (f"const m = await import({json.dumps(BUNDLE.as_uri())});"
              f"console.log(JSON.stringify({json.dumps(names)}.map((n) => typeof m[n])));")
    out = subprocess.run([NODE, "--input-type=module", "-e", script], check=True, capture_output=True, text=True)
    assert json.loads(out.stdout) == ["function"] * len(names)


def test_the_bundle_carries_its_styles_and_licenses():
    text = BUNDLE.read_text()
    assert "var(--primary)" in text and "--tw-border-style" in text   # the Tailwind build went in
    assert "MIT" in text and "lucide" in text.lower()


# ---- the chat window (web/vendor/duet-chat.js, built by ui/scripts/build-chat.mjs) ----------------

CHAT_BUNDLE = ROOT / "web" / "vendor" / "duet-chat.js"
CHAT_PAGE = ROOT / "web" / "flows-chat.js"
# A 17 MB bundle means the optional extras (code highlighting, diagrams, maths) went back in.
CHAT_BUNDLE_MAX_BYTES = 4_000_000


# Every page that loads the chat bundle, statically or when first needed.
CHAT_IMPORTERS = ["flows-chat.js", "companion.html", "builder/talk_panel.js"]


@pytest.mark.parametrize("page", CHAT_IMPORTERS)
def test_the_chat_bundle_exports_what_each_page_imports(page):
    # The bundle needs a DOM to load (its markdown library touches `document` on import), so this reads
    # the ES module's export list instead of importing it.
    source = (CHAT_PAGE.parent / page).read_text()
    wanted = re.findall(r'(?:import|const) \{([^}]*)\}\s*(?:from|=\s*await import\()\s*"/static/vendor/duet-chat\.js"', source)
    assert wanted, f"{page} no longer loads the chat bundle"
    exports = re.findall(r"export\s*\{([^}]*)\}", CHAT_BUNDLE.read_text())[-1]
    exported = {part.split(" as ")[-1].strip() for part in exports.split(",")}
    assert {n.strip() for names in wanted for n in names.split(",")} <= exported


def test_the_chat_bundle_is_themed_licensed_and_without_the_optional_extras():
    text = CHAT_BUNDLE.read_text()
    assert "--duet-accent" in text and "copilot-chat-input" in text        # chat.css went in
    assert "MIT" in text and "copilotkit" in text.lower()
    assert CHAT_BUNDLE.stat().st_size < CHAT_BUNDLE_MAX_BYTES


# ---- the call's chat window (ui/src/call-messages.ts): what the companion page shows -------------------

ESBUILD = ROOT / "ui" / "node_modules" / ".bin" / "esbuild"
CALL_MESSAGES = ROOT / "ui" / "src" / "call-messages.ts"


def _call_window(script: str):
    """Runs ``script`` with CallMessages in scope, compiled from its TypeScript source; returns what it prints."""
    if not ESBUILD.exists():
        pytest.skip("needs ui/node_modules (npm install in ui/)")
    module = subprocess.run([str(ESBUILD), str(CALL_MESSAGES), "--format=esm", "--log-level=error"],
                            check=True, capture_output=True, text=True).stdout
    out = subprocess.run([NODE, "--input-type=module", "-e", module + "\n" + script], check=True, capture_output=True, text=True)
    return json.loads(out.stdout)


def test_the_call_window_keeps_each_event_in_place_and_shows_a_typed_message_once():
    shown = _call_window("""
      const m = new CallMessages();
      const say = () => console.log(JSON.stringify(m.all().map((x) => [x.role, x.activityType || "", x.content.content ?? x.content])));
      m.take({type: "agent", reply_id: 1, text: "Hi", done: false});
      m.take({type: "agent", reply_id: 1, text: "Hi there", done: true});           // streamed: replaces itself
      m.take({type: "surfaces", items: [{message_id: "s1", activity_type: "a2ui-surface", content: {view: 1}}]});
      m.typed({id: "local", role: "user", content: "it is blank"});                // shows at once
      const before = m.all().length;
      m.take({type: "user", via: "text", text: "it is blank"});                     // the call's copy takes its place
      m.take({type: "surfaces", items: [{message_id: "s1", activity_type: "a2ui-surface", content: {answered: 1}}]});
      m.take({type: "user", via: "choice", text: "Still blank"});                   // a tapped choice was never typed
      m.take({type: "user", via: "photo", text: "", photo_id: "p1"});
      m.take({type: "show", reply_id: 2, block_id: 0, content: "**Steps**", done: true});
      console.log(JSON.stringify({before, after: m.all().map((x) => [x.role, x.activityType || "", x.content.content ?? x.content])}));
    """)
    assert shown["before"] == 3
    assert shown["after"] == [
        ["assistant", "", "Hi there"],
        ["activity", "a2ui-surface", {"answered": 1}],
        ["user", "", "it is blank"],
        ["user", "", "Still blank"],
        ["activity", "duet-photo", {"photoId": "p1", "caption": ""}],
        ["activity", "duet-show", "**Steps**"],
    ]


def test_the_call_window_starts_over_from_history():
    shown = _call_window("""
      const m = new CallMessages();
      m.typed({id: "local", role: "user", content: "lost"});
      m.take({type: "history", events: [{type: "user", via: "text", text: "hello"}, {type: "agent", reply_id: 3, text: "Hi"}]});
      console.log(JSON.stringify(m.all().map((x) => x.content)));
    """)
    assert shown == ["hello", "Hi"]
