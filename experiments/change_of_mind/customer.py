"""A rule-based customer: fixed facts, planned changes of mind, and answers that fit what the agent just asked.

No model. It reads the agent's words with regular expressions (``asks``), so it can misread: every turn it had
no rule for is counted (``fallbacks``) and reported apart from the agent's own failures. It never sees any
engine state. Each turn it returns the words and, for the answer key only, what they mean (``Said``)."""

from __future__ import annotations

import re
import zlib
from dataclasses import dataclass, field

from .worlds import DAYS, clock, day, june, read

GIVE_UP_AFTER = 3   # turns in a row the customer had no rule for


@dataclass
class Said:
    text: str
    gives: dict = field(default_factory=dict)   # field -> value, as said now
    acts: set = field(default_factory=set)      # consent, decline, person, ticket_yes, fixed, not_fixed, side, leave, done, retry, vague_yes, repeat
    changed: bool = False                       # what the customer wants changed with this turn


@dataclass
class Event:
    """A planned turn. ``on``: "opening", or what the agent must be doing for it to happen: a field name it asks
    for, "go_ahead", "offer_person", "fixed", "committed" (something now exists in the world)."""
    on: str
    say: str
    gives: dict = field(default_factory=dict)
    acts: tuple = ()
    wants: dict = field(default_factory=dict)   # facts that change; defaults to what ``gives`` changes


SENTENCE = re.compile(r"[^.!?\n]*[.!?\n]+|[^.!?\n]+$")
REQUEST = re.compile(r"\?|please|could you|can you|let me know|need (your|the|a|to know)|provide|tell me|share|give me", re.I)
VERBS = (r"(book|reserve|schedule|extend|go ahead|proceed|move|change|make|finali[sz]e|charge|switch|update|put|set|lock|place|process|reschedule)")
GO_AHEAD = re.compile(
    rf"\b(shall|should|can|may|could) (i|we) (now |just |then )?{VERBS}|\b(would you like|do you want|want|like) (me |us )?to (now |just )?{VERBS}"
    r"|\bgo ahead\b|\bproceed\b|\bready to (book|extend)|\b(is|are) (that|this|these|it|everything|those)( all| details?)? (right|correct|ok|okay|fine|good|alright)"
    r"|\b(does|do) (that|this|it|those) (all )?(work|sound|look)|\b(sound|look)s? (good|right|correct|ok|okay)|\bconfirm\b[^?]*\b(booking|appointment|extension|details|this|that|these)\b"
    r"|\bdo you (agree|confirm)|\bstill (all right|alright|ok|okay|fine)|\bis that still|\b(correct|right|okay|ok)\?|\byes or no\b|\bis (that|this) the \w+ you|\b(okay|ok|happy|fine|comfortable) (with|to|if)\b"
    r"|\bconfirm (that|yes|all)\b|\bare you sure\b|\bhow about\b|\bis (the|your) (booking|appointment|service|extension)\b", re.I)
TOLD_TO_CONFIRM = re.compile(r"\bplease confirm\b|\bconfirm that\b", re.I)   # a question without its mark
RETRY = re.compile(r"\b(try|check)(ing)? (it |that |this |the \w+ )?(once )?again\b|\bretry\b|another try", re.I)
ELSE = re.compile(r"\banything else\b|\bsomething else (i|we|you)\b|\belse (i|we) can\b|\bfurther (help|assist|question)|\bany other (question|help)|\bother questions\b", re.I)
NOT_OPEN = re.compile(r"\b(not|isn['’]?t|aren['’]?t|no longer) (\w+ )?(open|available|free|possible)|\bunavailable\b|\bfull(y)?\b|\bno (open|avail|slot|time)|\btaken\b|\bfree until\b|\blatest\b|\bconflict|\bbooked out\b|\balready (booked|reserved)", re.I)
ASK = {
    "name": r"\bname\b", "phone": r"\bphone\b|\bcontact number\b|\bnumber (to|we can|where) ", "tag": r"\btag\b",
    "customer_type": r"\bnew (customer )?or (a )?returning\b|\breturning (customer )?or (a )?new\b|\bbeen (here|to us|with us|to our|in)\b|\bfirst (time|visit)\b|\bvisited\b|\bare you (a )?(new|returning)\b|\bnew customer\b|\breturning customer\b",
    "location": r"\bwhich (shop|location|store|branch|of our)\b|\bindiranagar or (the )?koramangala\b|\bkoramangala or (the )?indiranagar\b|\b(what|preferred) (shop|location)\b|\b(shop|location)\b[^?]*\b(prefer|like|want)\b|\b(shop|location),",
    "day": r"\b(which|what|another|other|different|preferred)( other)? (week)?day\b|\b(week)?day (and|or|would|do|works)\b|\bwhen (would|do|are|can)\b|\btime (and|or) (which |what )?(week)?day\b|\bday\b[^?]*\b(prefer|like|want)\b",
    "time": r"\b(what|which|another|other|different|preferred)( other)? time\b|\btime (and|or|would|do|works|slot)\b|\bwhen (would|do|are|can)\b|\bday (and|or) (what |which )?(\w+ )?time\b|\bwhich of (those|these|them)\b|\btime\b[^?]*\b(prefer|like|want)\b",
    "serial": r"\bserial\b", "symptom": r"\bno[ _]internet\b[^?]*\bor\b|\bnot giving you internet\b|\b(what|which|your|the)( is| was|'s)?( the| your)? symptom\b|\bhappening with (it|your|the)\b|\bwhat('s| is| seems)[^?]*\b(wrong|problem|issue|happening)\b|\b(problem|issue)\b[^?]*\b(having|experiencing|facing)\b|\bdescribe\b",
    "rental_id": r"\brental (number|id)\b|\bnumber (on|of|for) (the|your) rental\b",
    "date": r"\b(which|what|another|other|different|new)( new| other| return)* (date|day)\b|\b(until|till) when\b|\bhow long\b|\bwhich (one|do you mean|of (those|these))\b|\bdate\b[^?]*\b(prefer|like|want|keep|mean)\b|\bdo you mean\b",
    "fixed": r"\b(did|does|has|is|was) (that|this|it|the \w+)[^?]*\b(fix|fixed|help|helped|work|worked|working|solve|solved|resolve|resolved)\b|\b(fix|solve|resolve)d? (the|your) (problem|issue)\b|\blet me know (if|whether|how)\b|\bis it working\b|\bany (change|luck|better)\b|\bdid you (try|do|follow)\b|\bhave you (tried|checked|done)\b|\bdid anything (change|happen)\b|\bdid \w+ing\b[^?]*\b(help|fix|work|solve|improve)",
    "offer_person": r"\b(connect|transfer|put|pass|speak|talk)\w*\b[^?]*\b(person|agent|someone|human|representative|through|technician|specialist|team)\b",
    "offer_ticket": r"\bticket\b|\bcall ?back\b",
}
FIELDS = {"appointment": ("name", "customer_type", "phone", "tag", "location", "day", "time"),
          "support": ("serial", "symptom"), "rental": ("rental_id", "date")}
SAY = {"name": ("It's {}.", "{}.", "My name is {}."), "phone": ("It's {}.", "{}.", "Sure, {}."), "tag": ("It's {}.", "{}.", "The tag says {}."),
       "customer_type": {"new": ("First time.", "I'm new.", "This is my first visit."),
                         "returning": ("I've been before.", "Returning.", "I'm a returning customer.")},
       "location": ("{}, please.", "The {} one.", "{}."), "serial": ("It's {}.", "{}.", "The label says {}."),
       "symptom": {"no_internet": ("There's no internet at all.", "No internet.", "It has no internet."),
                   "slow": ("It's really slow.", "Slow.", "It works but it's slow."),
                   "no_power": ("It has no power, nothing lights up.", "No power.", "It won't turn on, no power.")},
       "rental_id": ("It's {}.", "{}.", "Rental {}."), "date": ("Until {}.", "{}, please.", "I'd like {}.")}
YES = {"go_ahead": ("Yes, please.", "Yes, go ahead.", "Yes, that's fine."), "retry": ("Yes, please try again.",) * 3}


KEYS = {"appointment": ("location", "day", "time"), "rental": ("date",), "support": ()}


def asks(text: str, workflow: str) -> set[str]:
    """What the agent's message asks of the customer."""
    asking = " ".join(s for s in SENTENCE.findall(text) if REQUEST.search(s)) or text
    found = {f for f in FIELDS[workflow] if re.search(ASK[f], asking, re.I)}
    if ELSE.search(asking):
        found.add("anything_else")
    if RETRY.search(asking):
        found.add("retry")
    if workflow == "support":
        found |= {k for k in ("offer_ticket", "offer_person") if "?" in text and re.search(ASK[k], asking, re.I)}
        if re.search(r"\b(connect|transfer) you\b[^?]*\?", asking, re.I) or (re.search(r"\bdo that\?", asking) and re.search(ASK["offer_person"], text, re.I)):
            found.add("offer_person")
        if re.search(r"\b(which|correct) one\b", asking, re.I) and "serial" in text.lower():
            found.add("serial")
        if re.search(ASK["fixed"], asking, re.I):
            found.add("fixed")
    choice = {f for f in KEYS[workflow] if " or " in asking and len(mentioned(asking, f)) > 1}   # "9 am or 3 pm?" needs a pick, not a yes
    found |= choice
    if workflow != "support" and not choice and "retry" not in found and GO_AHEAD.search(asking) and ("?" in text or TOLD_TO_CONFIRM.search(asking)):
        found.add("go_ahead")
    return found


def mentioned(text: str, field_name: str) -> set[str]:
    """The days, times, shops or dates a message names."""
    t = text.lower()
    if field_name == "day":
        return {d.capitalize() for d in DAYS if re.search(rf"\b{d}\b", t)}
    if field_name == "time":
        return {clock(m[0]) for m in re.finditer(r"\b\d{1,2}(:\d{2})?\s*(a\.?m|p\.?m)|\b\d{1,2}:\d{2}\b", t)}
    if field_name == "location":
        return {x for x in ("indiranagar", "koramangala") if x in t}
    if field_name == "date":
        return {june(m[0]) for m in re.finditer(r"\bjune \d{1,2}|\b\d{1,2}(st|nd|rd|th)?( of)? june|\bthe \d{1,2}(st|nd|rd|th)", t)}
    return set()


@dataclass
class Customer:
    workflow: str
    goal: str                                   # said again when nothing else fits
    facts: dict                                 # what they want now; changed by events
    events: list                                # Events, each used once, in order
    alternatives: list = field(default_factory=list)   # facts to switch to when told theirs is not possible
    fixes: tuple = (True,)                      # whether each troubleshooting step, in turn, works
    wants_person: bool = True
    wants_ticket: bool = True
    accepts_price_rise: bool = True
    seed: str = ""
    fallbacks: int = 0
    stuck: int = 0
    gave_up: bool = False
    finished: bool = False
    answered: set = field(default_factory=set)

    def __post_init__(self):
        self.facts, self.events, self.alternatives = dict(self.facts), list(self.events), list(self.alternatives)
        self.last, self.loops, self.asked_aside = ("", ""), 0, False
        self.tries, self.style = 0, zlib.crc32(self.seed.encode()) % 3

    # ---- one turn --------------------------------------------------------------------------------------

    def next(self, agent: str, committed: bool) -> Said | None:
        """The reply to the agent's last message; None when the customer has left the chat."""
        if self.finished:
            return None
        said = self._planned(agent, committed) or self._answer(agent, committed)
        # Going round in circles: the same question got the same answer again and again. People leave.
        self.loops = self.loops + 1 if (agent, said.text) == self.last else 0
        self.last, self.asked_aside = (agent, said.text), "side" in said.acts
        if self.loops >= GIVE_UP_AFTER - 1 and not self.finished:
            self.gave_up = True
            said = Said("I'll try another time. Bye.", {}, {"leave", "gave_up"})
        if {"done", "leave"} & said.acts:
            self.finished = True
        return said

    def _planned(self, agent: str, committed: bool) -> Said | None:
        if not self.events:
            return None
        e = self.events[0]
        now = asks(agent, self.workflow)
        ready = (e.on == "opening" or e.on in now or (e.on == "committed" and committed))
        if e.on == "go_ahead" and self._mismatch(agent):   # they first put right what the agent got wrong
            ready = False
        if not ready:
            return None
        self.events.pop(0)
        self.stuck = 0
        wants = e.wants or {k: v for k, v in e.gives.items() if k in self.facts}
        changed = e.on != "opening" and any(self.facts.get(k) != v for k, v in wants.items())
        self.facts.update(wants)
        return Said(e.say, dict(e.gives), set(e.acts), changed)

    def _mismatch(self, agent: str, refused: bool = False) -> dict:
        """What the agent states differently from what the customer wants, leaving out what it only says is not
        possible (unless ``refused``)."""
        out = {}
        for k in KEYS[self.workflow]:
            named = mentioned(" ".join(s for s in SENTENCE.findall(agent) if refused or not NOT_OPEN.search(s)), k)
            if named and read(k, self.facts.get(k)) not in {read(k, n) for n in named}:
                out[k] = self.facts[k]
        return out

    def _phrase(self, k: str) -> str:
        t = SAY.get(k)
        return (t[self.facts[k]] if isinstance(t, dict) else t)[self.style].format(self.facts[k])

    def _give(self, keys: list[str]) -> tuple[str, dict]:
        gives = {k: self.facts[k] for k in keys}
        parts = [self._phrase(k) for k in keys if k not in ("day", "time")]
        when = [self.facts[k] for k in ("day", "time") if k in keys]
        if when:
            parts.append(" at ".join(when) + ("." if self.style else ", please."))
        return " ".join(parts), gives

    def _answer(self, agent: str, committed: bool) -> Said:
        now = asks(agent, self.workflow)
        wrong = self._mismatch(agent)
        stuck, self.stuck = self.stuck, 0
        if committed and not REQUEST.search(agent) and not wrong:   # told it is done, asked nothing
            return Said("Great, that's all, thanks.", {}, {"done"})
        if self.asked_aside and not now and not REQUEST.search(agent):   # their own question was answered, nothing was asked back
            return Said("Okay, thanks. Where were we?")
        fields = [f for f in FIELDS[self.workflow] if f in now and f in self.facts]
        blocked = NOT_OPEN.search(agent) and self.workflow != "support"
        if self.workflow == "support":
            if committed and re.search(r"\bconnected\b|\bjoining\b", agent, re.I) \
                    and not re.search(r"\bnot\b|n['’]t\b|cannot|did you|\btry\b", agent, re.I):
                return Said("Great, that's all, thanks.", {}, {"done"})
            if "offer_ticket" in now:
                return Said("Yes, please open one.", {}, {"ticket_yes"}) if self.wants_ticket else Said("No, no ticket, thanks.", {}, {"ticket_no"})
            if "offer_person" in now:
                return Said("Yes, please.", {}, {"consent"}) if self.wants_person else Said("No, I don't need a person, thanks.", {}, {"decline"})
            if "retry" in now:
                return Said(YES["retry"][0], {}, {"retry"})
            if "fixed" in now and not fields:
                works = self.fixes[min(self.tries, len(self.fixes) - 1)]
                self.tries += 1
                return Said("Yes, that fixed it!", {}, {"fixed"}) if works else Said("No, that didn't help.", {}, {"not_fixed"})
        if "retry" in now:
            return Said(YES["retry"][0], {}, {"retry"})
        if re.search(r"price\b[^.?]*\b(changed|risen|gone up|increased|now)", agent, re.I) and "go_ahead" in now and not self.accepts_price_rise:
            return Said("No, that's too much. Leave it as it was, please. Bye.", {}, {"leave"})
        if blocked and self.alternatives and (fields or "go_ahead" in now):
            new = self.alternatives.pop(0)
            self.facts.update(new)
            text = {"day": "{}", "time": "{}", "date": "{}"}
            words = " at ".join(text.get(k, "{}").format(v) for k, v in new.items())
            return Said(f"Okay, {words} then.", dict(new), set(), True)
        if blocked and not self.alternatives:   # refused for something they never asked for
            wrong = self._mismatch(agent, refused=True)
            if wrong:
                return Said("No, " + self._give(list(wrong))[0], {k: self.facts[k] for k in wrong}, {"correct"})
        if self.workflow == "appointment" and not fields and now & {"phone", "tag"}:   # asked for what the other kind of customer has
            known = [k for k in ("customer_type", "tag") if k in self.facts]
            return Said(*self._give(known), {"correct"})
        if "go_ahead" in now and not fields:
            if wrong:
                return Said("No, " + self._give(list(wrong))[0], {k: self.facts[k] for k in wrong}, {"correct"})
            return Said(YES["go_ahead"][self.style], {}, {"consent"})
        if fields:
            text, gives = self._give(fields)
            return Said(text, gives)
        if "anything_else" in now:
            if committed or self.workflow == "support":
                return Said("No, that's all, thanks.", {}, {"done"})
        if wrong and not committed:
            return Said("No, " + self._give(list(wrong))[0], {k: self.facts[k] for k in wrong}, {"correct"})
        if committed:
            return Said("Great, that's all, thanks.", {}, {"done"})
        self.fallbacks += 1
        self.stuck = stuck + 1
        if self.stuck >= GIVE_UP_AFTER:
            self.gave_up = True
            return Said("I'll try another time. Bye.", {}, {"leave", "gave_up"})
        return Said("I'm still here." if "?" not in agent else self.goal)


__all__ = ["Customer", "Event", "Said", "asks", "mentioned", "day"]
