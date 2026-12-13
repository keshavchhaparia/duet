import pytest

from duet.pairing import JoinRefused, PairingCodes, spoken_digits, spoken_url


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _codes(clock, **kw):
    args = dict(length=6, ttl_s=60, max_failures=3, failure_window_s=100, clock=clock)
    return PairingCodes(**(args | kw))


def test_code_redeems_once():
    codes = _codes(Clock())
    code = codes.issue("call1")
    assert len(code) == 6 and code.isdigit()
    assert codes.redeem(code, "ip") == "call1"
    with pytest.raises(JoinRefused):
        codes.redeem(code, "ip")


def test_code_expires():
    clock = Clock()
    codes = _codes(clock)
    code = codes.issue("call1")
    clock.t += 61
    with pytest.raises(JoinRefused):
        codes.redeem(code, "ip")


def test_new_code_cancels_old_one():
    codes = _codes(Clock())
    old = codes.issue("call1")
    new = codes.issue("call1")
    assert old != new  # a clash is a one-in-a-million event
    with pytest.raises(JoinRefused):
        codes.redeem(old, "ip")
    assert codes.redeem(new, "ip") == "call1"


def test_revoked_with_call():
    codes = _codes(Clock())
    code = codes.issue("call1")
    codes.revoke("call1")
    with pytest.raises(JoinRefused):
        codes.redeem(code, "ip")


def test_wrong_guesses_rate_limit_the_client_even_for_a_right_code():
    clock = Clock()
    codes = _codes(clock)
    code = codes.issue("call1")
    for _ in range(3):
        with pytest.raises(JoinRefused):
            codes.redeem("000000" if code != "000000" else "111111", "attacker")
    with pytest.raises(JoinRefused, match="too many"):
        codes.redeem(code, "attacker")
    assert codes.redeem(code, "someone-else") == "call1"


def test_rate_limit_window_slides():
    clock = Clock()
    codes = _codes(clock)
    for _ in range(3):
        with pytest.raises(JoinRefused):
            codes.redeem("x", "ip")
    clock.t += 101
    code = codes.issue("call1")
    assert codes.redeem(code, "ip") == "call1"


def test_spoken_digits_groups_for_tts():
    assert spoken_digits("482193") == "4 8 2, 1 9 3"


def test_spoken_url_keeps_port_and_path():
    assert spoken_url("http://localhost:7870/join") == "localhost colon 7 8 7 0 slash join"
    assert spoken_url("http://192.168.0.4:7870/join") == "1 9 2 dot 1 6 8 dot 0 dot 4 colon 7 8 7 0 slash join"


def test_join_link_carries_the_code_in_the_fragment():
    # The fragment never reaches the server, so the code stays out of access logs
    from duet.pairing import join_link
    assert join_link("http://localhost:7870/join", "482193") == "http://localhost:7870/join#code=482193"
