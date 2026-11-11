from loopedits import detector as D


def test_no_loop_in_distinct_tokens():
    assert D.detect(list(range(1000, 1300))) is None


def test_cycle_is_detected_inside_the_cycle_region():
    distinct = list(range(1000, 1300))
    cyc = list(range(5000, 5020))
    seq = distinct + cyc * 30
    t = D.detect(seq)
    assert t is not None and len(distinct) < t <= len(distinct) + D.W + 3 * 20 + D.STEP
    assert D.detect(seq, think_end=len(distinct) + 20) is None       # only the thinking span is scanned
    later = D.detect(seq, start=t)
    assert later is None or later > t


def test_third_occurrence_rule():
    block = list(range(100, 164))                                    # one 64-token window
    assert D.detect(block * 2) is None                               # seen twice: not a loop
    assert D.detect(block * 3) == 3 * D.W                            # seen a third time


def test_period_and_think_end():
    distinct = list(range(1000, 1300))
    cyc = list(range(5000, 5020))
    seq = distinct + cyc * 30
    assert D.period(seq, D.detect(seq)) == 20
    assert D.think_end([1, 2, 9, 3], 9) == 2 and D.think_end([1, 2, 3], 9) == 3


def test_loop_share():
    cyc = list(range(5000, 5020)) * 30
    assert D.loop_share([cyc, list(range(400))], close_id=-1) == 0.5
