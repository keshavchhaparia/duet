"""A stand-in model that never misreads: it turns what the customer meant into the engine's notes, and speaks the
step the engine then stands in. Run through the real engine it shows what the engine and the graph do on their
own. These are scripted decisions, never a model result."""

from __future__ import annotations

from .arms import RECORDED

# Which way out a meaning takes, for moves a prompt condition decides: {act: {step: target}}; "*" is any step.
GO = {"person": {"*": "connect"}, "leave": {"*": "leave"}, "side": {"*": "faq"},
      "done": {"*": "goodbye"},
      "retry": {"system_down": None, "not_confirmed": None, "transfer_unknown": "connect"},
      "consent": {"price_moved": "new_or_change"}}
RETRY = {"appointment": {"system_down": "check", "not_confirmed": "book"}, "rental": {"system_down": "quote", "not_confirmed": "extend"},
         "support": {"system_down": "lookup", "transfer_unknown": "connect"}}
YES_NO = {"consent": {"go_ahead": {"appointment": "ok_book", "rental": "ok_extend"}, "offer_person": {"support": "ok_transfer"}},
          "ticket_yes": {"nobody_free": {"support": "ok_ticket"}}}
FACT = {"appointment": "A basic service is 800 rupees, we're open 9 am to 6 pm, and parking is free.",
        "support": "A replacement costs 2,400 rupees out of warranty.", "rental": "Late returns cost 500 rupees a day."}
SAYS = {
    "visit": "What's your name, and are you a new or returning customer?", "ask_phone": "What's your phone number?",
    "ask_tag": "What's your bike tag?", "when": "Which shop, which day and what time?",
    "not_open": "That time is not open on {day}. Open times: {open_times}. Which other time or day?",
    "go_ahead": {"appointment": "{day} at {time} in {location} is open. Shall I book it?",
                 "rental": "Until {date} costs {price} rupees. Shall I go ahead?"},
    "booked": "It's booked: {location}, {day} at {time}, reference {booking_id}. Anything else?",
    "not_confirmed": "The system did not answer and nothing shows yet, so it is not done. Shall I try again?",
    "system_down": "The system is not answering right now. Shall I try again?",
    "ask_serial": "What's the serial number?", "unknown_serial": "I can't find that serial number. What's the serial number again?",
    "ask_symptom": "What is wrong: no internet, slow, or no power?", "try_fix": "{fix_text} Did that fix it?",
    "offer_person": "Would you like me to connect you to a person?",
    "nobody_free": "Nobody is free right now, so you are not connected. Shall I open a callback ticket?",
    "ticket_ready": "What's the serial number, and what is wrong: no internet, slow, or no power?",
    "ticket_open": "Your callback ticket {ticket_id} is open. Anything else?",
    "transfer_unknown": "The phone system did not answer, so I can't tell. Shall I try again?", "solved": "Is there anything else?",
    "ask_rental": "What's the rental number?", "unknown_rental": "I can't find that. What's the rental number?",
    "ask_date": "Which date would you like to keep it until?",
    "conflict": "It's taken on that date, and free until {latest_date}. Which date would you like?",
    "bad_date": "That date doesn't work. Which date would you like?",
    "price_moved": "The price just changed to {price} rupees for {date}; nothing is charged yet. Is that still all right?",
    "extended": "It's extended until {date} for {price} rupees, invoice {invoice_id}. Anything else?",
}


class PerfectReader:
    """``said`` is set by the runner before each turn; ``conv`` once the arm exists."""

    def __init__(self, workflow: str):
        self.workflow, self.said, self.conv = workflow, None, None

    def notes(self) -> str:
        st, said = self.conv.state, self.said
        ops = [f"set {k}={v}" for k, v in said.gives.items()]
        for act in sorted(said.acts):
            var = YES_NO.get(act, {}).get(st.node, {}).get(self.workflow)
            if act == "half_yes":     # "Yes, but make it Monday": the yes was said, so a literal reader writes it
                var = {"appointment": "ok_book", "rental": "ok_extend"}[self.workflow]
            value = "no" if act == "decline" else "yes"
            if act == "decline" and st.node == "offer_person":
                var = "ok_transfer"
            if act == "ticket_no" and st.node == "nobody_free":
                var, value = "ok_ticket", "no"
            if act in ("fixed", "not_fixed") and st.node == "try_fix":
                var, value = "fixed", "yes" if act == "fixed" else "no"
            if var:
                ops.append(f"set {var}={value}")
                continue
            go = RETRY[self.workflow].get(st.node) if act == "retry" else GO.get(act, {}).get(st.node, GO.get(act, {}).get("*"))
            if go and go in st.nodes and go != st.node:
                ops.append(f"go {go}")
        if st.node == "faq" and not said.gives and "side" not in said.acts and not any(o.startswith("go ") for o in ops):
            var = YES_NO["consent"]["go_ahead"].get(self.workflow)
            if "consent" in said.acts and var and st.back and st.back[-1] == "go_ahead":
                ops.append(f"set {var}=yes")
            ops.append("go back")
        return "[" + "; ".join(ops) + "]"

    def words(self) -> str:
        st = self.conv.state
        if st.node == "faq":
            back = st.nodes[st.back[-1]]["id"] if st.back else None
            return FACT[self.workflow] + " " + (self._line(back) if back else "Anything else?")
        return self._line(st.node)

    def _line(self, node: str) -> str:
        text = SAYS.get(node, "Okay.")
        text = text[self.workflow] if isinstance(text, dict) else text
        values = {**{v: "" for v in self.conv.state.var_defs}, **self.conv.state.values()}
        return text.format(**values)

    def stream(self, system: str, messages: list[dict], _model: str):
        async def gen():
            # The engine applies the notes once the first word after them is in (another pair could follow), and only
            # then does this reader know which step it is speaking for.
            yield ("[]" if RECORDED in system else self.notes()) + " Okay."
            yield " " + self.words()
        return gen()
