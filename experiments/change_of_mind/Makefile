# Run from the repo root: make -f experiments/change_of_mind/Makefile <target> OUT=/path/to/results
# Only `full` and `extract` use a model, and only one served on this machine.
OUT  ?= out/change_of_mind
PY   := uv run --offline --no-sync python
ARMS ?= P,D,F
REPS ?= 3
MINUTES ?= 60
COM  := $(PY) -m experiments.change_of_mind

.PHONY: smoke test scripted full extract reproduce report demo

smoke:      ## six development cases through the real engine, no model, no network, seconds
	$(COM).run scripted --split dev --arms both

test:       ## the experiment's tests and the engine's
	$(PY) -m pytest -q tests

scripted:   ## the 66 cases through the real engine with scripted notes
	mkdir -p $(OUT)
	rm -f $(OUT)/scripted_before_fix.jsonl $(OUT)/scripted_after_fix.jsonl
	$(COM).run scripted --split all --arms D --out $(OUT)/scripted_before_fix.jsonl
	$(COM).run scripted --split all --arms F --out $(OUT)/scripted_after_fix.jsonl

full:       ## runs the local model again (hours); resumes; stops if the address is not this machine
	mkdir -p $(OUT)
	$(COM).run model --arms $(ARMS) --reps $(REPS) --minutes $(MINUTES) --out $(OUT)/model.jsonl

extract:    ## runs the local model again on fixed transcripts
	mkdir -p $(OUT)
	$(COM).extract --minutes $(MINUTES) --out $(OUT)/extract.jsonl

reproduce:  ## every table again from the saved conversations, graded again; no model
	$(COM).report $(OUT)/model*.jsonl --out $(OUT) --arms $(ARMS) --regrade
	test ! -f $(OUT)/extract.jsonl || $(COM).extract_report $(OUT)/extract.jsonl --out $(OUT)

report: reproduce

demo:       ## the debugger from the saved scripted runs, then serve it on this machine
	$(COM).demo.build --scripted $(OUT)/scripted_before_fix.jsonl $(OUT)/scripted_after_fix.jsonl --out $(OUT)/demo/index.html
	python3 -m http.server 8127 --bind 127.0.0.1 --directory $(OUT)/demo
