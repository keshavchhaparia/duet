"""Two agents whose setup let a caller past a question that mattered (experiments/off_script, third round): the vet booked a
cat that kept vomiting without asking about warning signs, the plumber took a town for an address. Scripted replies."""

import json
from datetime import date, datetime, timezone

import pytest

from duet.flows.assistant.lint import lint
from duet.flows.conversation import FlowConversation
from duet.flows.graph import CallState, as_offered, days_text, full_date, system_prompt, today_text, wrong_weekday
from duet.flows.mocks import mock_tool
from experiments.off_script.agents import ROOT, load

VOMITING = "[set pet_issue=keeps vomiting; set pet_name=Juniper; set pet_species=cat; go collect_booking_details] I'll book that."


async def play(name: str, *turns: str | tuple[str, ...], answers: dict | None = None, caller: tuple[str, ...] = (),
               started: datetime | None = None):
    """The agent after each of these replies of the model, one to a message of the caller's (or several, in a
    tuple). ``answers``: what a tool returns, in place of its own test answer. ``caller``: their messages, when it matters what they are."""
    replies: list[str] = []

    def model(*_):
        async def words():
            yield replies.pop(0) if replies else "[stay] Go on."
        return words()

    async def tool(spec, args):
        return (answers or {}).get(spec["id"]) or (await mock_tool(spec, args) if spec.get("mock") else {})
    conv, said = FlowConversation(load(name), "chat", stream=model, tool=tool), []
    conv.state.started = started or conv.state.started
    said.append("".join([p async for p in conv.start()]))
    for i, reply in enumerate(turns):
        replies[:] = [reply] if isinstance(reply, str) else reply
        said.append("".join([p async for p in conv.send(caller[i] if i < len(caller) else "...")]))
    return conv, said


async def test_the_vet_does_not_go_on_to_booking_before_the_warning_signs_are_asked_about():
    conv, said = await play("vet", VOMITING)
    assert conv.state.node == "understand_issue" and "trouble breathing" in said[-1]


@pytest.mark.parametrize("answer, ends", [("[set warning_signs=yes; stay] That is urgent.", "transfer_urgent_call"), ("[set warning_signs=no; stay] Good.", None)])
async def test_the_answer_decides_between_the_vet_on_call_and_a_booking(answer, ends):
    conv, _ = await play("vet", VOMITING, answer)
    assert (conv.ended or {}).get("id") == ends and (ends or conv.state.node == "collect_booking_details")


async def test_an_emergency_said_outright_is_not_held_up_by_the_question():
    conv, _ = await play("vet", "[set pet_issue=cannot breathe; go prepare_on_call_transfer] That is urgent.")
    assert conv.ended["id"] == "transfer_urgent_call"


async def test_a_town_is_no_address():
    conv, _ = await play("plumbing", "[set service_area=Fairhaven; go check_routine_slots] Sure.")
    conv.state.settle("routine_details")
    conv.state.transition([("set", "customer_name", "Leon Mercer"), ("go", "routine_service_area_check")])
    assert conv.state.node == "routine_details"
    assert conv.state.transition([("set", "service_address", "8 Rowan Street")])[0] == "routine_callback"


ROUTINE = "[set service_address=9 Tanner Row; set service_area=Bramley Hill; go check_routine_slots] Sure."
TABLE = "[set party_size=4; set reservation_date=2027-02-06; set reservation_time=6 pm] Sure."
FREEZE = ("[] Hi.", "[set member_number=7777; set dob=03/11/1994; go freeze_verify] Sure.")


@pytest.mark.parametrize("agent, turns, step", [
    ("plumbing", (ROUTINE, "[go gas_smell_safety] Please leave the building."), "gas_smell_safety"),
    ("plumbing", (ROUTINE, "[go emergency_details] That is urgent."), "emergency_details"),
    ("gym", (*FREEZE, "[go cancel_verify] Okay."), "cancel_offer"),
    ("gym", (*FREEZE, "[go change_verify] Okay."), "change_choose_plan"),
    ("dental", ("[set caller_name=Mina; go get_name] Sure.", "[go ask_whose_file] Of course."), "ask_whose_file"),
    ("dental", ("[go ask_whose_file] Sure.", "[go get_name] Of course."), "get_name"),
    ("restaurant", ("[] Hi.", "[set party_size=12; go large_party_contact] Sure.", TABLE), "contact_details_requested"),
])
async def test_a_caller_who_changes_their_mind_halfway_gets_there(agent, turns, step):
    conv, _ = await play(agent, *turns)
    assert conv.state.node == step


@pytest.mark.parametrize("answer, ends", [("yes", "booking_confirmed_allergy"), ("no", "booking_confirmed")])
async def test_no_table_is_booked_before_a_severe_allergy_is_asked_about(answer, ends):
    contact = "[set guest_name=Lena Ortiz; set phone=07700 900144] Thanks."
    conv, said = await play("restaurant", "[] Hi.", TABLE.replace("] Sure", "; go booking_details] Sure"), contact)
    assert conv.state.node == "contact_details_requested" and "severe allergy" in said[-1]
    conv, _ = await play("restaurant", "[] Hi.", TABLE.replace("] Sure", "; go booking_details] Sure"), contact, f"[set severe_allergy={answer}; set booking_notes=nuts] Noted.")
    assert conv.ended["id"] == ends


async def test_a_time_that_has_just_gone_is_followed_by_the_others():
    conv, _ = await play("vet", "[set pet_issue=losing feathers; set pet_name=Kiwi; set pet_species=other; set warning_signs=no] Sure.",
                         "[set owner_name=Wen Li; set owner_phone=0402555153] Thanks.",
                         ("[set appointment_slot=tomorrow at 11:30 AM] Sure.", "[] That one has gone. 9:00 AM?"))
    assert conv.state.node == "slot_taken"
    async for _ in conv.send("..."):
        pass
    conv.state.transition([("set", "appointment_slot", "tomorrow at 9:00 AM"), ("go", "book_regular_appointment")])
    assert conv.state.node == "book_regular_appointment" and conv.state.vars["appointment_slot"].value == "tomorrow at 9:00 AM"


@pytest.mark.parametrize("agent, step", [("B1-northside_plumbing_phone_agent", "gas_smell_safety"), ("B2-peak_fitness_membership_helper", "cancel_verify")])
def test_the_check_names_a_choice_that_cannot_be_changed_to(agent, step):
    def stuck(raw):
        return [f for f in lint(raw) if "lets the caller choose" in f]
    assert any(step in f for f in stuck(json.loads((ROOT / f"experiments/pilot-study/agents/{agent}.json").read_text())))
    assert not any(step in f for f in stuck(load({"B1": "plumbing", "B2": "gym"}[agent[:2]])))


def test_the_check_names_a_detail_the_call_can_leave_without():
    def named(agent):
        return [f for f in lint(agent) if "without waiting for it" in f]
    assert any("contact_details_requested" in f and "severe_allergy" in f for f in named(load("experiments/pilot-study/agents/B3-olive_ember_reservations.json")))
    assert not any("severe_allergy" in f for f in named(load("restaurant")))
    assert not any(named(load(a)) for a in ("vet", "plumbing", "dental", "receptionist", "orders", "leads", "support"))


@pytest.mark.parametrize("today, says", [
    ((2026, 12, 30), "January 1 to December 29 is in 2027, December 30 to December 31 is in 2026."),
    ((2026, 6, 10), "January 1 to June 9 is in 2027, June 10 to December 31 is in 2026."),
    ((2027, 1, 1), None),       # the whole year is still to come
])
def test_the_agent_is_told_which_year_a_day_to_come_is_in(today, says):
    st = CallState(load("receptionist"), "chat")
    st.started = datetime(*today, 17, tzinfo=timezone.utc)
    assert (says in today_text(st)) if says else "is in" not in today_text(st)


@pytest.mark.parametrize("name, fact", [("gym", "No fees are charged while it is frozen"), ("plumbing", "call-out fee of $85"), ("returns", "30 days")])
def test_the_agents_are_played_with_their_documents(name, fact):
    agent = load(name)
    st = CallState(agent, node=agent["start_node_id"], channel="chat")
    assert not st.quarry_kbs() and fact in system_prompt(st)


@pytest.mark.parametrize("size", ["12", "50"])     # 50 would be given a demo by phone, and no number was asked for
async def test_a_lead_who_wants_to_try_it_first_gives_no_phone_number(size):
    conv, _ = await play("leads", "[set need=rotas; go qualify] Sure.", f"[set team_size={size}; set timeline=this month; go contact] Your details?",
                         "[go trial_details] Of course.")
    assert conv.state.node == "trial_details"
    conv, said = await play("leads", "[set need=rotas; go qualify] Sure.", f"[set team_size={size}; set timeline=this month; go contact] Your details?",
                            "[go trial_details] Of course.", "[set full_name=Greta Moss; set email=greta@mossdeli.example] Thanks.")
    assert conv.ended["id"] == "start_trial" and "trial link to greta@mossdeli.example" in said[-1]


@pytest.mark.parametrize("answer, ends", [({"error": "503"}, "handoff_failed"), ({"queued": False}, "handoff_failed"), (None, "handoff_complete")])
async def test_nobody_is_said_to_have_been_told_when_the_hand_over_failed(answer, ends):
    conv, _ = await play("returns", ("[go handoff_step] Sure.", "[] ..."), answers={"handoff_to_person": answer})
    assert conv.ended["id"] == ends


def test_the_check_names_a_failure_told_as_a_success_and_a_caller_with_nobody_to_go_to():
    built = json.loads((ROOT / "experiments/pilot-study/agents/B4-linen_loom_returns_assistant.json").read_text())
    assert any("handoff_step goes to handoff_complete when it works and when it fails" in f for f in lint(built))
    assert not any("when it fails" in f for name in ("returns", "vet") for f in lint(load(name)))   # the vet's leads to a real transfer
    assert any("No global transfer" in f for f in lint(load("gym"))) and not any("No global transfer" in f for f in lint(load("receptionist")))


ORDER = {"lookup_order": {"found": True, "order_id": "ord_1001", "delivery_date": "2026-11-20", "items_text": "A1 - Duvet, A2 - Pillowcases"}}


async def test_the_same_request_is_not_sent_again_in_one_turn_when_its_answer_leads_back_to_it():
    given = "[set order_number=LL1001; set email=lena@example.com; set selected_item_ids=duvet; set requested_resolution=refund; go collect_order_details] Sure."
    wrong = {**ORDER, "create_return": {"status": "item_not_found_in_order"}}
    conv, said = await play("returns", given, ("[set unused_confirmed=yes; go create_return_step] Right.", "[stay] That is not on the order. A1 or A2?"), answers=wrong)
    sent = [r for r in conv.state.tool_results if r["tool"] == "create_return"]
    assert len(sent) == 1 and conv.state.node == "pick_item_again" and "A1 or A2" in said[-1]
    conv, _ = await play("returns", given, ("[set unused_confirmed=yes; go create_return_step] Right.", "[stay] A1 or A2?"),
                         ("[set selected_item_ids=A1] Thanks.", "[stay] Still no."), answers=wrong)
    assert [r["args"]["item_ids"] for r in conv.state.tool_results if r["tool"] == "create_return"] == ["duvet", "A1"]


@pytest.mark.parametrize("note, booked", [("", False), ("; set booking_notes=severe coeliac", True)])
async def test_a_severe_allergy_is_not_booked_without_the_note_the_guest_is_told_of(note, booked):
    conv, _ = await play("restaurant", "[set party_size=2; set reservation_date=2027-03-12; set reservation_time=6 pm; go booking_details] Sure.",
                         f"[set guest_name=Amit Sen; set phone=07700900155; set severe_allergy=yes{note}] Thanks.")
    assert any(r["tool"] == "reserve" for r in conv.state.tool_results) is booked


@pytest.mark.parametrize("shown, says", [
    ('{"delivery_date": "2026-11-20"}', " (counted from today: 2026-11-20 is 40 days ago)"),
    ('{"at": "2026-12-31T09:00:00Z", "again": "2026-12-31", "paid": "2026-12-30"}', " (counted from today: 2026-12-31 is 1 day from now; 2026-12-30 is today)"),
    ('{"code": "2026-02-30", "phone": "12026-11-201", "day": "Tuesday"}', ""),
])
def test_the_agent_is_told_how_far_a_date_in_a_result_is(shown, says):
    st = CallState(load("returns"), "chat")
    st.started = datetime(2026, 12, 30, 17, tzinfo=timezone.utc)
    assert days_text(st, shown) == says


async def test_an_order_is_shown_with_the_days_since_its_delivery():
    conv, _ = await play("returns", "[set order_number=LL1001; set email=lena@example.com; go collect_order_details] Sure.")
    assert "is 10 days ago" in system_prompt(conv.state)


@pytest.mark.parametrize("asked, answer, booked", [
    ("What time would you like?", "yes that's fine", False),       # yes to nothing in particular: which one is read back
    ("9:30 am, 2:15 pm or 4:00 pm?", "yes that's fine", False),
    ("The first is 9:30 am. Does that suit you?", "yes that's fine", True),
    ("What time would you like?", "yes, 9:30 am", True),
    ("What time would you like?", "first one", True),
])
async def test_a_yes_to_no_time_in_particular_does_not_book_one(asked, answer, booked):
    clinic = {"patient_lookup": {"patient": {"found": "yes"}}, "check_availability": {"slots": "9:30 am, 2:15 pm or 4:00 pm"},
              "book_appointment": {"booking": {"id": "BSD-1", "status": "confirmed"}}}
    conv, said = await play("dental", "[set visit_type=checkup; set preferred_day=Tuesday; go get_name] Your name?",
                            ("[set caller_name=Nadia Brook; go lookup_patient] Thanks.", f"[stay] {asked}"),
                            "[set appointment_time=9:30 am; go book] Great.", "[confirm appointment_time; go book] Great.",
                            answers=clinic, caller=("a checkup on Tuesday", "Nadia Brook", answer, "yes"))
    assert ("You're all set" in said[3]) is booked and "9:30 am" in said[3], said
    assert [r["tool"] for r in conv.state.tool_results].count("book_appointment") == 1


@pytest.mark.parametrize("said, kept", [
    ("Saturday", "2027-01-02"), ("tomorrow", "2027-01-01"), ("today", "2026-12-31"), ("wednesday", "2027-01-06"),
    ("Thursday", "Thursday"),       # today is one: this or the next is not for code to say
    ("2027-03-12", "2027-03-12"), ("next weekend", "next weekend"),
])
def test_a_weekday_is_worked_out_where_a_full_date_is_wanted(said, kept):
    assert full_date(said, date(2026, 12, 31)) == kept


async def test_a_table_for_saturday_is_asked_for_by_its_date():
    conv, _ = await play("restaurant", "[set party_size=5; set reservation_date=Saturday; set reservation_time=6 pm; go booking_details] Sure.")
    sent = [r["args"]["date"] for r in conv.state.tool_results if r["tool"] == "check_table"]
    # On a Saturday it may be this one or the next: no date, so nothing is looked up and the caller is asked which.
    # (The call's day is the agent's, not this machine's, so the two are not compared.)
    assert all(date.fromisoformat(day).weekday() == 5 for day in sent)


CLINIC = {"patient_lookup": {"patient": {"found": "yes"}}, "check_availability": {"slots": "9:30 am, 2:15 pm or 4:00 pm"},
          "book_appointment": {"booking": {"id": "BSD-1", "status": "confirmed"}}}


async def test_a_time_that_is_not_open_is_not_booked_and_the_agent_says_so():
    conv, said = await play("dental", "[set visit_type=checkup; set preferred_day=Wednesday; go get_name] Your name?",
                            ("[set caller_name=Irena Horak; go lookup_patient] Thanks.", "[stay] What time works best for you?"),
                            "[set appointment_time=10 am; stay] 10 am isn't open right now, but we do have 9:30 am.",
                            "[set appointment_time=9:30; go book] Great.", answers=CLINIC, caller=("checkup", "Irena Horak", "10 am", "9:30 then"))
    assert "10 am isn't open" in said[3] and "all set" not in said[3]
    assert [r["args"]["time"] for r in conv.state.tool_results if r["tool"] == "book_appointment"] == ["9:30 am"]


@pytest.mark.parametrize("said, taken", [("10 am", None), ("4", "4:00 pm"), ("4 pm", "4:00 pm"), ("4pm", "4:00 pm"), ("4 p.m.", "4:00 pm"),
                                         ("2:15", "2:15 pm"), ("9.30", "9:30 am"), ("Tuesday 9:30 am", "9:30 am"), ("2 pm", None), ("9:30 AM", "9:30 am"), ("", None)])
def test_a_choice_is_kept_as_it_was_offered(said, taken):
    assert as_offered(said, ["9:30 am", "2:15 pm", "4:00 pm"]) == taken


async def test_a_new_day_and_time_together_are_looked_up_not_measured_against_the_old_day():
    conv, _ = await play("dental", "[set visit_type=checkup; set preferred_day=Wednesday; go get_name] Your name?",
                         ("[set caller_name=Irena Horak; go lookup_patient] Thanks.", "[stay] What time works best for you?"),
                         ("[set preferred_day=Monday; set appointment_time=4:00 pm; stay] Let me look.", "[set fits=yes] Good."),
                         answers=CLINIC, caller=("checkup", "Irena Horak", "Monday at 4 then"))
    assert conv.state.values()["preferred_day"] == "Monday" and conv.state.values()["appointment_time"] == "4:00 pm"


@pytest.mark.parametrize("change", ["appointment_time=2:15 pm", "preferred_day=Monday", "visit_type=cleaning", "caller_name=Irena Novak"])
async def test_a_change_after_booking_goes_to_the_front_desk_and_books_nothing_more(change):
    conv, _ = await play("dental", "[set visit_type=checkup; set preferred_day=Wednesday; go get_name] Your name?",
                         ("[set caller_name=Irena Horak; go lookup_patient] Thanks.", "[stay] 9:30, 2:15 or 4?"), "[set appointment_time=9:30 am; go book] Great.",
                         "[confirm appointment_time; go book] Great.", f"[set {change}; stay] Sure.",
                         answers=CLINIC, caller=("checkup", "Irena Horak", "9:30 am", "yes", "change that"))
    assert [r["tool"] for r in conv.state.tool_results].count("book_appointment") == 1 and conv.ended["id"] == "front_desk"


async def test_a_return_reason_corrected_afterwards_makes_no_second_return():
    conv, _ = await play("orders", ("[set order_number=10377; set return_reason=wrong size; go ask_order] Let me check.", "[set fits=yes] Good."),
                         "[set return_reason=damaged; stay] Sorry.")
    assert [r["tool"] for r in conv.state.tool_results].count("create_return") == 1 and conv.ended["id"] == "team"


@pytest.mark.parametrize("said, right", [
    ("Tuesday 16 December", False), ("Wednesday 16 December", True), ("Thursday, December 16th", True),     # gone by, and the next
    ("Tuesday 5 January", True), ("Mon 5 Jan", False), ("Tuesday the 5th of January", True), ("Tuesday 5 January 2028", False),
    ("5 January", True), ("Tuesday", True), ("next Tuesday in January", True), ("Friday 3 September", True), ("Friday May 7 or Monday May 10", True),
    ("Tuesday Martin", True), ("2027-01-05", True), ("may be Monday", True)])
def test_a_day_whose_weekday_and_date_do_not_go_together_is_no_day(said, right):
    assert (wrong_weekday(said, date(2026, 12, 31)) == "") is right


async def test_such_a_day_is_not_looked_up_and_the_model_is_told_why():
    script = ["[set intent=book; set service=check-up; go get_name] Your name and number?", "[set caller_name=Maya Chen; set phone=5550142; go ask_service] Which day?",
              ("[set preferred_date=Tuesday 16 December; go check_slots] Let me look.", "[] The 16th is a Wednesday. Which day do you mean?")]
    conv, _ = await play("receptionist", *script, caller=("a check-up", "Maya Chen, 5550142", "Tuesday 16 December"), started=datetime(2026, 12, 31, 18, tzinfo=timezone.utc))
    assert not conv.state.tool_results and conv.state.vars["preferred_date"].value is None
    assert "The 16th is a Wednesday" in _[-1]
    assert "December 16, 2026 has gone by and was a Wednesday" in system_prompt(conv.state)


async def test_words_that_take_such_a_day_as_given_are_not_said_and_the_question_names_what_is_wrong():
    script = ["[set intent=book; set service=check-up; go get_name] Your name and number?", "[set caller_name=Maya Chen; set phone=5550142; go ask_service] Which day?",
              ("[set preferred_date=Monday 24 March; stay] Monday 24 March, is that right?", "[] "), ("[confirm preferred_date; go check_slots] Let me look.", "[] ")]
    conv, said = await play("receptionist", *script, caller=("a check-up", "Maya Chen, 5550142", "Monday 24 March", "Yes, that's right"), started=datetime(2026, 12, 31, 18, tzinfo=timezone.utc))
    assert said[-2:] == ["March 24, 2027 is a Wednesday. Which day works best for you?"] * 2 and not conv.state.tool_results


@pytest.mark.parametrize("given, taken", [("after work", False), ("7 pm", True), ("noon", True)])
async def test_a_detail_described_as_a_clock_time_takes_only_one(given, taken):
    conv, _ = await play("restaurant", (f"[set party_size=2; set reservation_time={given}; go booking_details] Sure.", "[] What time?"))
    assert bool(conv.state.vars["reservation_time"].value) is taken
    assert ("is no clock time" in system_prompt(conv.state)) is not taken


@pytest.mark.parametrize("said, asked_again", [("Ah, no worries then, 7 was the only time that worked.", False), ("Do you have parking?", True)])
async def test_a_question_is_not_put_again_to_someone_who_has_let_it_go(said, asked_again):
    full = {"check_table": {"available": False, "alternatives": ["6:30 pm", "8:15 pm"]}}
    _, told = await play("restaurant", ("[set party_size=2; set reservation_date=2027-01-01; set reservation_time=7:00 pm; go booking_details] Sure.",
                                        "[] 7 is full. Would 6:30 or 8:15 do?"), "[stay] That is fine.", answers=full, caller=("2 at 7 tomorrow", said))
    assert ("Which of those times works better for you?" in told[-1]) is asked_again


async def test_what_they_asked_of_a_lookup_is_told_before_the_call_goes_on():
    # "Was it delivered? If so I need to return it" heard only that the return was set up (2026-12-31).
    conv, said = await play("orders", ("[set order_number=10377; set return_reason=damaged; go ask_order] Let me check.",
                                       "[set fits=yes; set return_reason=damaged] It was delivered on Monday. Shall I go on?"))
    assert conv.state.node == "return_created"
    assert "delivered on Monday" in said[-1] and "Shall I" not in said[-1] and said[-1].index("Monday") < said[-1].index("RT-")


@pytest.mark.parametrize("wrote, ends", [("[set appointment_time=2:15 pm; go book] Booking.", "booked"), ("[go front_desk] I'll pass you on.", "front_desk")])
async def test_a_time_still_open_after_a_corrected_name_is_booked_without_the_word_for_it(wrote, ends):
    # The reply left "fits" out, was dropped four times over, and the caller heard "Sorry, I lost that" (2026-12-31).
    conv, said = await play("dental", "[set visit_type=cleaning; go get_name] Your name?", ("[set caller_name=Jordan Lee; go lookup_patient] Thanks.", "[stay] Which day?"),
                            ("[set preferred_day=Tuesday; go check_slots] Ok.", "[] 9:30, 2:15 or 4:00?"),
                            ("[set appointment_time=2:15 pm; set caller_name=Jordan Park; go book] Great.", wrote, "[] Bye."),
                            answers=CLINIC, caller=("cleaning", "Jordan Lee", "Tuesday", "2:15 pm. Oh sorry, it'd be Jordan Park now"))
    assert (conv.ended or {}).get("id", conv.state.node) == ends and "lost that" not in said[-1]
