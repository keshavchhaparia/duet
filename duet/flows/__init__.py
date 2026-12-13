"""Node-graph conversation flows.

The engine is plain Python with no Pipecat: each reply opens
with a notes bracket (``[set k=v; go node]``) that code applies before anything is said, so moving between
nodes costs no second model call. Duet adds the shells around it: chat (REST + SSE) and voice (Pipecat).

    graph.py        the call's state and the rules that move it
    graph_turn.py   one agent reply, from model stream to text
    flow_config.py  the agent file: defaults and validation
    tools.py        webhook tools; kb_search.py knowledge lookup; code_node.py code nodes
    common.py       settings and the OpenAI client
    history.py      the conversation as the engine reads it
"""
