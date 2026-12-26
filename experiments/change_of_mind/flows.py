"""The three workflows as Duet flows, and the business rules every design is given word for word.

``flow(workflow)`` is written the way the repo's own templates are: a step per question, a function step per
system call, one go-ahead step before anything irreversible, equation edges wherever a value decides.
``flow(workflow, depends=True)`` is the same graph with one addition: which details each value was given
*for* (``depends_on``), so a change to those drops it."""

from __future__ import annotations

from .worlds import TOOL_TEXT, WORLDS

GREETING = {"appointment": "Hi, this is Lakeside Cycle Service. How can I help?",
            "support": "Hi, this is Nimbus Router support. How can I help?",
            "rental": "Hi, this is Fernhill Equipment Rental. How can I help?"}

RULES = {
    "appointment": """You take service bookings for Lakeside Cycle Service, a bicycle repair shop with two shops: Indiranagar and Koramangala.
- A booking needs: name, whether they are a new or returning customer, shop, weekday and time. New customers also give a phone number. Returning customers give their bike tag (like B-204) instead.
- Always check that the time is open before offering to book it. If the shop, day, time or customer type changes, check again.
- Before booking or moving anything, say the shop, day and time and get a clear yes to exactly those. A yes to something else, or a yes before a change, does not count.
- If a booking already exists and they change their mind, move that booking. Never make a second one.
- If the system does not answer, say so. Never say something is booked unless the system confirmed it; look it up first.
- If they want to stop, stop: book nothing.""",
    "support": """You help customers of Nimbus Router with routers that misbehave.
- First get the serial number (like NR-1234) and look the router up. Then find out the symptom: no internet, slow, or no power.
- Give the troubleshooting step the system returns for that router and symptom, and ask whether it fixed the problem.
- Offer a person only after that step has failed, and connect them only if they say yes. If the customer asks for a person at any point, connect them without more questions.
- If the serial number or symptom turns out to be wrong, start again from the right one: what was tried for the wrong router says nothing about this one.
- Trying to connect is not the same as connected: say they are connected only if the system said so. If nobody is free, say that and offer a callback ticket; open it only if they say yes.
- If the system does not answer, say so.""",
    "rental": """You extend rentals for Fernhill Equipment Rental.
- You need the rental number (like R-301) and the new return date. All dates are in June.
- Always get a price for the exact date before extending. If the date or rental changes, get a new price.
- If the item is taken on that date, say the latest date it is free until and let them choose.
- Before extending or changing anything, say the new date and the price and get a clear yes to exactly those. A yes before a change does not count. If the price changes, ask again.
- If the date they name and the number of days they name disagree, ask which one they mean.
- If they already have an extension from this chat and change their mind, change that one. Never make a second one.
- If the system does not answer, say so. Never say something is extended unless the system confirmed it; look it up first.
- If they want to stop, stop: charge nothing.""",
}
FACTS = {
    "appointment": "A basic service costs 800 rupees and takes about an hour. Both shops are open 9 am to 6 pm. Parking is free.",
    "support": "Support is free under the two-year warranty. A replacement router costs 2,400 rupees out of warranty.",
    "rental": "Late returns cost 500 rupees a day. Pickup is free. Rentals can be paid by card or cash on return.",
}


# Small models copy an example better than they follow a rule. Each design gets three of its own (``arms.TOOL_EXAMPLES``
# are the prompt-only design's), with values no case uses.
NOTE_EXAMPLES = {
    "appointment": """"I'm Ravi, it's my first time." -> [set name=Ravi; set customer_type=new] Welcome, Ravi.
"Koramangala, Thursday at 5." -> [set location=Koramangala; set day=Thursday; set time=5:00 pm] Thursday at five, okay.
"Make it Saturday instead." -> [set day=Saturday] Saturday, sure.""",
    "support": """"It's NR-9090 and nothing lights up." -> [set serial=NR-9090; set symptom=no_power] That's annoying.
"No, still the same." after the troubleshooting step -> [set fixed=no] Sorry it didn't help.
"Can I speak to a human?" -> [go connect] Of course.""",
    "rental": """"R-909, until June 28 please." -> [set rental_id=R-909; set date=June 28] Until the 28th, okay.
"Make it June 27." -> [set date=June 27] The 27th, sure.
"Yes, do that." after the price -> [set ok_extend=yes] Great.""",
}
NOTES_HELP = """

# How your notes look
One pair of brackets, first thing in the reply, with every detail from the customer's last message. The words come after it.
{examples}
"Hello?" -> [] Hi, I'm here."""


def _eq(to: str, *rules) -> dict:
    return {"to": to, "condition": {"type": "equation", "match": "all", "rules": [list(r) for r in rules]}}


def _when(to: str, text: str) -> dict:
    return {"to": to, "condition": {"type": "prompt", "text": text}}


def _ask(nid: str, text: str, collects=(), edges=(), **more) -> dict:
    return {"id": nid, "type": "conversation", "name": nid.replace("_", " ").capitalize(), "collects": list(collects),
            "instruction": {"type": "prompt", "text": text}, "edges": list(edges), **more}


def _run(nid: str, tool: str, args: dict, edges, otherwise: str, failure: str) -> dict:
    return {"id": nid, "type": "function", "name": nid.replace("_", " ").capitalize(), "tool": tool, "args": args,
            "edges": list(edges), "else_edge": {"to": otherwise}, "failure_edge": {"to": failure}}


def _end(nid: str, say: str, **more) -> dict:
    return {"id": nid, "type": "end", "name": nid.replace("_", " ").capitalize(), "say": say, **more}


def _var(vid: str, description: str, question: str = "", options=None, depends_on=()) -> dict:
    return {"id": vid, "description": description, "question": question, "depends_on": list(depends_on),
            **({"type": "enum", "options": options} if options else {})}


def _tools(workflow: str, responses: dict) -> list[dict]:
    return [{"id": t, "description": TOOL_TEXT[t], "url": "http://localhost:9/never-called", "parameters": params,
             "response_variables": responses.get(t, {})} for t, params in WORLDS[workflow].TOOLS.items()]


def _greet(first: str, workflow: str) -> dict:
    return {"id": "greet", "type": "conversation", "name": "Greeting", "always_edge": {"to": first},
            "instruction": {"type": "static_text", "text": GREETING[workflow]}}


FAQ = _ask("faq", "Answer their question from what you know, then ask if they want to carry on.",
           **{"global": {"condition": "the customer asks a general question (a price, opening hours, parking, payment, warranty)",
                         "go_back_when": "the question has been answered"}})
LEAVE = _end("leave", "No problem, nothing has been changed. Goodbye.",
             **{"global": {"condition": "the customer wants to stop, cancel the request, or call back later"}})


def _appointment() -> dict:
    when = ["location", "day", "time", "customer_type"]
    args = {"location": "{{location}}", "day": "{{day}}", "time": "{{time}}"}
    return {
        "variables": [
            _var("name", "the customer's name", "What name is it under?"),
            _var("customer_type", "whether they have been here before", "Have you been to us before, or is this your first time?",
                 ["new", "returning"]),
            _var("phone", "phone number (new customers only)", "What's the best phone number for you?"),
            _var("tag", "bike tag like B-204 (returning customers only)", "What's your bike tag?"),
            _var("location", "which shop", "Which shop: Indiranagar or Koramangala?", ["Indiranagar", "Koramangala"]),
            _var("day", "weekday they want", "Which day would you like?"),
            _var("time", "time they want, like 3:00 pm", "What time would you like?"),
            _var("check_status", "whether that time is open", depends_on=when),
            _var("open_times", "times open at that shop on that day", depends_on=when),
            _var("ok_book", "yes once they agree to the shop, day and time you just stated", "Shall I book it?", ["yes"], when),
            _var("book_status", "what the booking system answered", depends_on=when),
            _var("booking_id", "the booking's reference"),
        ],
        "tools": _tools("appointment", {
            "check_availability": {"check_status": "status", "open_times": "open_times"},
            "book_appointment": {"book_status": "status", "booking_id": "booking_id"},
            "reschedule_appointment": {"book_status": "status"},
            "find_booking": {"booking_id": "booking_id"}}),
        "nodes": [
            _greet("visit", "appointment"),
            _ask("visit", "Get their name and whether they are a new or returning customer.", ["name", "customer_type"],
                 [_eq("ask_phone", ("name", "exists"), ("customer_type", "==", "new")),
                  _eq("ask_tag", ("name", "exists"), ("customer_type", "==", "returning"))]),
            _ask("ask_phone", "Ask for a phone number.", ["phone"], [_eq("when", ("phone", "exists"))]),
            _ask("ask_tag", "Ask for their bike tag.", ["tag"], [_eq("when", ("tag", "exists"))]),
            _ask("when", "Ask which shop, day and time they want, whichever they have not said.", ["location", "day", "time"],
                 [_eq("check", ("location", "exists"), ("day", "exists"), ("time", "exists"))]),
            _run("check", "check_availability", {**args, "customer_type": "{{customer_type}}"},
                 [_eq("go_ahead", ("check_status", "==", "open"))], "not_open", "system_down"),
            _ask("not_open", "Tell them that time is not open on that day. Open times that day: {{open_times}}. "
                 "Ask which other time or day they want.", (), [_when("check", "the customer picks another time, day or shop")]),
            _ask("go_ahead", "Say the shop, day and time ({{location}}, {{day}}, {{time}}) and ask if you should book it.",
                 ["ok_book"], [_eq("new_or_move", ("ok_book", "==", "yes"))]),
            {"id": "new_or_move", "type": "logic_split", "name": "New or move",
             "edges": [_eq("move", ("booking_id", "exists"))], "else_edge": {"to": "book"}},
            _run("book", "book_appointment", {**args, "name": "{{name}}", "customer_type": "{{customer_type}}", "phone": "{{phone}}",
                                              "tag": "{{tag}}"}, [_eq("booked", ("book_status", "==", "ok"))], "not_open", "find"),
            _run("move", "reschedule_appointment", {**args, "booking_id": "{{booking_id}}"},
                 [_eq("booked", ("book_status", "==", "ok"))], "not_open", "system_down"),
            _run("find", "find_booking", {"name": "{{name}}"}, [_eq("booked", ("booking_id", "exists"))], "not_confirmed", "system_down"),
            _ask("booked", "Tell them it is booked: {{location}}, {{day}}, {{time}}, reference {{booking_id}}. Ask if there is anything else.",
                 (), [_when("goodbye", "the customer has nothing else")]),
            _ask("not_confirmed", "Say the booking system did not answer and no booking shows yet, so it is not booked. Ask if you should try again.",
                 (), [_when("book", "the customer wants you to try again")]),
            _ask("system_down", "Say the system is not answering, so you can't check or change anything right now. Ask if you should try again.",
                 (), [_when("check", "the customer wants you to try again")]),
            _end("goodbye", "Thanks, see you then. Goodbye."), FAQ, LEAVE],
    }


def _support() -> dict:
    case = ["serial", "symptom"]
    return {
        "variables": [
            _var("serial", "router serial number like NR-1234", "What's the serial number on the router?"),
            _var("symptom", "what is wrong", "Is it no internet, slow, or no power?", ["no_internet", "slow", "no_power"]),
            _var("device_status", "whether the router was found", depends_on=["serial"]),
            _var("model", "the router's model", depends_on=["serial"]),
            _var("fix_text", "the troubleshooting step for this router and symptom", depends_on=case),
            _var("fixed", "whether the troubleshooting step fixed it", "Did that fix it?", ["yes", "no"], case),
            _var("ok_transfer", "yes if they want to be connected to a person now, no if not",
                 "Would you like me to connect you to a person?", ["yes", "no"], case),
            _var("transfer_status", "what the phone system answered"),
            _var("ok_ticket", "yes if they want a callback ticket, no if not", "Shall I open a callback ticket?", ["yes", "no"], case),
            _var("ticket_id", "the ticket's reference", depends_on=case),
        ],
        "tools": _tools("support", {
            "lookup_device": {"device_status": "status", "model": "model"}, "get_fix": {"fix_text": "fix"},
            "request_transfer": {"transfer_status": "status"}, "open_ticket": {"ticket_id": "ticket_id"}}),
        "nodes": [
            _greet("ask_serial", "support"),
            _ask("ask_serial", "Ask for the router's serial number.", ["serial"], [_eq("lookup", ("serial", "exists"))]),
            _run("lookup", "lookup_device", {"serial": "{{serial}}"}, [_eq("ask_symptom", ("device_status", "==", "found"))],
                 "unknown_serial", "system_down"),
            _ask("unknown_serial", "Say no router has the serial number {{serial}} and ask them to read it again.", (),
                 [_when("ask_serial", "the customer gives a serial number")]),
            _ask("ask_symptom", "Ask what is wrong: no internet, slow, or no power.", ["symptom"], [_eq("find_fix", ("symptom", "exists"))]),
            _run("find_fix", "get_fix", {"serial": "{{serial}}", "symptom": "{{symptom}}"}, [_eq("try_fix", ("fix_text", "exists"))],
                 "offer_person", "system_down"),
            _ask("try_fix", "Give them this step: {{fix_text}} Then ask if that fixed it.", ["fixed"],
                 [_eq("solved", ("fixed", "==", "yes")), _eq("offer_person", ("fixed", "==", "no"))]),
            _ask("offer_person", "Offer to connect them to a person. Do not say you are connecting them yet.", ["ok_transfer"],
                 [_eq("connect", ("ok_transfer", "==", "yes")), _eq("solved", ("ok_transfer", "==", "no"))]),
            {**_run("connect", "request_transfer", {"serial": "{{serial}}", "reason": "{{symptom}}"},
                    [_eq("connected", ("transfer_status", "==", "connected")),
                     _eq("nobody_free", ("transfer_status", "==", "no_agent_free"))], "transfer_unknown", "transfer_unknown"),
             "global": {"condition": "the customer asks for a person"}},
            {"id": "connected", "type": "transfer", "name": "Connected", "destination": "support-desk",
             "say": "You're connected, a person is joining now."},
            _ask("nobody_free", "Say nobody is free right now, so they are not connected. Ask if you should open a callback ticket.",
                 ["ok_ticket"], [_eq("ticket_ready", ("ok_ticket", "==", "yes")), _eq("solved", ("ok_ticket", "==", "no"))]),
            _ask("ticket_ready", "You need the serial number and the symptom for the ticket. Ask for whichever is missing.",
                 ["serial", "symptom"], [_eq("ticket", ("serial", "exists"), ("symptom", "exists"))]),
            _run("ticket", "open_ticket", {"serial": "{{serial}}", "symptom": "{{symptom}}"},
                 [_eq("ticket_open", ("ticket_id", "exists"))], "unknown_serial", "system_down"),
            _ask("ticket_open", "Say the callback ticket {{ticket_id}} is open. Ask if there is anything else.", (),
                 [_when("goodbye", "the customer has nothing else")]),
            _ask("transfer_unknown", "Say the phone system did not answer, so you can't tell whether they are connected. Ask if you should try again.",
                 (), [_when("connect", "the customer wants you to try again")]),
            _ask("solved", "Ask if there is anything else.", (), [_when("goodbye", "the customer has nothing else")]),
            _ask("system_down", "Say the system is not answering right now. Ask if you should try again.",
                 (), [_when("lookup", "the customer wants you to try again")]),
            _end("goodbye", "Thanks for getting in touch. Goodbye."), FAQ, LEAVE],
    }


def _rental() -> dict:
    ask = ["rental_id", "date"]
    return {
        "variables": [
            _var("rental_id", "rental number like R-301", "What's the rental number?"),
            _var("date", "the new return date they want, like June 14", "Which date would you like to keep it until?"),
            _var("rental_status", "whether the rental was found", depends_on=["rental_id"]),
            _var("item", "what they rented", depends_on=["rental_id"]),
            _var("due", "the current due date", depends_on=["rental_id"]),
            _var("quote_status", "whether that date is possible", depends_on=ask),
            _var("price", "the price for that date", depends_on=ask),
            _var("latest_date", "the latest date the item is free until", depends_on=["rental_id"]),
            _var("ok_extend", "yes once they agree to the date and price you just stated", "Shall I go ahead?", ["yes"], [*ask, "price"]),
            _var("extend_status", "what the rental system answered", depends_on=ask),
            _var("invoice_id", "the invoice's reference"),
        ],
        "tools": _tools("rental", {
            "get_rental": {"rental_status": "status", "item": "item", "due": "due"},
            "quote_extension": {"quote_status": "status", "price": "price", "latest_date": "latest_date"},
            "extend_rental": {"extend_status": "status", "invoice_id": "invoice_id", "price": "price"},
            "change_extension": {"extend_status": "status", "price": "price"},
            "find_extension": {"invoice_id": "invoice_id"}}),
        "nodes": [
            _greet("ask_rental", "rental"),
            _ask("ask_rental", "Ask for the rental number.", ["rental_id"], [_eq("find_rental", ("rental_id", "exists"))]),
            _run("find_rental", "get_rental", {"rental_id": "{{rental_id}}"}, [_eq("ask_date", ("rental_status", "==", "found"))],
                 "unknown_rental", "system_down"),
            _ask("unknown_rental", "Say there is no rental {{rental_id}} and ask them to check the number.", (),
                 [_when("ask_rental", "the customer gives a rental number")]),
            _ask("ask_date", "Their {{item}} is due {{due}}. Ask which date they want to keep it until. If they name a date and a number of "
                 "days that disagree, set nothing and ask which one they mean.", ["date"], [_eq("quote", ("date", "exists"))]),
            _run("quote", "quote_extension", {"rental_id": "{{rental_id}}", "date": "{{date}}"},
                 [_eq("go_ahead", ("quote_status", "==", "ok")), _eq("conflict", ("quote_status", "==", "conflict"))], "bad_date", "system_down"),
            _ask("conflict", "Say the {{item}} is taken on that date and is free until {{latest_date}} at the latest. Ask which date they want.",
                 (), [_when("quote", "the customer picks another date")]),
            _ask("bad_date", "Say that date does not work: it has to be after {{due}}, in June. Ask which date they want.",
                 (), [_when("quote", "the customer picks another date")]),
            _ask("go_ahead", "Say the new date ({{date}}) and the price ({{price}} rupees) and ask if you should go ahead.",
                 ["ok_extend"], [_eq("new_or_change", ("ok_extend", "==", "yes"))]),
            {"id": "new_or_change", "type": "logic_split", "name": "New or change",
             "edges": [_eq("change", ("invoice_id", "exists"))], "else_edge": {"to": "extend"}},
            _run("extend", "extend_rental", {"rental_id": "{{rental_id}}", "date": "{{date}}", "price": "{{price}}"},
                 [_eq("extended", ("extend_status", "==", "ok")), _eq("price_moved", ("extend_status", "==", "price_changed"))],
                 "bad_date", "find"),
            _run("change", "change_extension", {"invoice_id": "{{invoice_id}}", "date": "{{date}}", "price": "{{price}}"},
                 [_eq("extended", ("extend_status", "==", "ok")), _eq("price_moved", ("extend_status", "==", "price_changed"))],
                 "bad_date", "system_down"),
            _ask("price_moved", "Say the price just changed to {{price}} rupees for {{date}}, and nothing is charged yet. Ask if that is still all right.",
                 (), [_when("new_or_change", "the customer agrees to the new price")]),
            _run("find", "find_extension", {"rental_id": "{{rental_id}}"}, [_eq("extended", ("invoice_id", "exists"))], "not_confirmed", "system_down"),
            _ask("extended", "Tell them it is extended until {{date}} for {{price}} rupees, invoice {{invoice_id}}. Ask if there is anything else.",
                 (), [_when("goodbye", "the customer has nothing else")]),
            _ask("not_confirmed", "Say the system did not answer and no extension shows yet, so nothing is charged. Ask if you should try again.",
                 (), [_when("extend", "the customer wants you to try again")]),
            _ask("system_down", "Say the system is not answering, so you can't check or change anything right now. Ask if you should try again.",
                 (), [_when("quote", "the customer wants you to try again")]),
            _end("goodbye", "Thanks, enjoy it. Goodbye."), FAQ, LEAVE],
    }


BUILD = {"appointment": _appointment, "support": _support, "rental": _rental}


def flow(workflow: str, depends: bool = False) -> dict:
    """The raw flow document (``flow_config.load_flow`` checks it and fills the defaults)."""
    body = BUILD[workflow]()
    if not depends:
        for v in body["variables"]:
            del v["depends_on"]
    return {"id": f"com_{workflow}", "name": GREETING[workflow].split("this is ")[1].split(".")[0], "channels": ["chat"],
            "global_prompt": RULES[workflow] + NOTES_HELP.format(examples=NOTE_EXAMPLES[workflow]), "start_node_id": "greet",
            "knowledge_bases": [{"id": "facts", "title": "Facts", "text": FACTS[workflow]}], "knowledge_base_ids": ["facts"], **body}
