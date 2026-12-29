---
name: how-the-engine-works
description: How Duet's flow engine runs a conversation (one model call per turn, notes, code deciding the next step, channels, rules and safety nets). Read before designing or debugging anything, so your changes work with the engine instead of against it.
---

# How the engine runs a conversation

The same engine runs voice calls and web chats; a conversation runs in one channel (see channels-and-components).

## One model call per turn
- Each turn of the person gets one model reply. The prompt holds:
  - the current node and every way out of it, with the instruction of the node each one leads to;
  - the global nodes;
  - every variable and whether it is settled;
  - in chat, or on a call with its page open, the components showing now.
- The reply starts with a short **notes** bracket that the caller never hears. In it the model records what it took from the turn:
  - `set`: a value the caller gave;
  - `confirm`: the caller said yes to a read-back;
  - `wrong`: a value was corrected;
  - `go`: the way out it chose;
  - `call`: a tool it called.
- When the engine has asked a question before sending something (a tool with `ask_first`), the answer is noted like any other detail: `set TOOL=yes`, `set TOOL=no`, or `set TOOL=open` when the caller said something else. If the notes leave it out, the model is asked for them once more. After a no, the same request is not reached or asked about again until one of its details changes or the caller asks for it after all.
- Code applies the notes before any word is spoken. The model proposes and code decides. If code lands somewhere other than where the model expected, the reply is redone once from the right place.

## The order code checks the ways out
1. A global node the model chose that ends the call, transfers it or runs something. A caller whose news is urgent is not asked for it again first.
2. A correction to an earlier detail, which returns the call to the node that collects it. If everything there is known, the call walks on by itself.
3. Any other global node the model chose.
4. From an aside (a global node with a go-back condition), the way back.
5. The node's own transitions:
   - the always transition;
   - equation transitions, in order;
   - the prompt transition the model chose;
   - the else transition.

After landing, code walks on by itself through nodes that need no speech: an extract node whose variables are settled follows its equations, a logic split picks its transition, and function and code nodes run.

**What this means for design:**
- Corrections need no back transitions. Never draw "go back to ask_name" edges.
- An equation can only see settled values. A detail that needs confirming is not settled until the caller confirms it.
- Put narrower conditions before broader ones.

## What is configurable (all per agent, in the builder)
- **rules:** how the agent speaks in each situation:
  - `before_system_step`: the words just before a tool or code step runs;
  - `before_handoff`: just before a transfer, an ending or a fixed line;
  - `read_back`, or `say_back` when implicit_confirm is on;
  - `in_step`;
  - `manner`: every reply;
  - `after_system_step`.

  Change these only when the person wants the agent's manner changed everywhere.
- **safety_nets:** what code adds or holds back:
  - add the missing read-back question;
  - add the step's question when a reply asks nothing;
  - hold words before a fixed line;
  - drop a sentence that announces a transfer the call is not making, and ask the step's question.

  All are on by default. Turn one off only for a measured reason.
- **implicit_confirm:** off by default. When on, a read-back the caller lets pass counts as a yes. Off is safer for spellings, emails and numbers.
- **filler_after_ms:** a function or code node's "say while it runs" line plays only if the step takes longer than this.
- **messages_kept:** how many of the latest messages the model reads each turn. Older ones are left out. Settled values are kept as state, so anything a long call must remember should be a variable.
- **llm.model and llm.reasoning_effort**, and an optional model override on a conversation node. reasoning_effort is ignored for gpt-4.x models.
- **style** (spoken replies) and **chat_style** (written replies): the defaults make replies short and fitting for the channel. Rarely need changing.
- **knowledge_lookup:** whole or search (knowledge-bases).

## What the engine already does (don't repeat it in prompts)
- Keeps replies short, plain and spoken, one question at a time.
- Reads back details that need confirming on voice, and asks again after a correction. In chat, typed details arrive exact and are not read back.
- Says a filler while a slow tool runs.
- Sends a tool marked `changes` once for the same arguments, even if the caller cuts in, and never says it failed or worked when no answer came.
- Holds the notes format and its ground rules, including resisting jailbreaks.

A node instruction that says "keep it short", "ask one question at a time" or "confirm the email" adds nothing and can conflict with the rules.
