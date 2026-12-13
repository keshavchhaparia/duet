

def test_spoken_part_drops_show_blocks_even_cut_off():
    from duet.processors import spoken_part
    assert spoken_part("Here you go. <show>**Steps**\n1. Menu</show> Start with the first one.") == \
        "Here you go. Start with the first one."
    assert spoken_part("You're good <show>") == "You're good"
    assert spoken_part("<show>only a card</show>") == ""
