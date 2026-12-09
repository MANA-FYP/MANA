"""Steering around something in the path (mana_core.steer): which side, no flip-flop, a gap too
narrow is blocked, "Way clear, go ahead." once."""

import math

from mana_core.decision import Priority
from mana_core.messages import NOTICE, Message, MessageQueue
from mana_core.steer import GO_AHEAD, LEFT, RIGHT, SteerGuide, close_side, move_text

inf, nan = math.inf, math.nan
HZ = 0.1  # the 3D camera's frames, 10 a second


def play(guide, frames, t0=0.0, queue=None, what=""):
    """Each frame (left, ahead, right) in turn; the lines said, with their times."""
    said = []
    for i, (left, ahead, right) in enumerate(frames):
        t = t0 + i * HZ
        if m := guide.on_frame(left, ahead, right, t, queue, what):
            said.append((round(t, 2), m.text))
    return said


def play_shifts(guide, frames, t0=0.0):
    """As play, each frame (left, ahead, right, left move, right move)."""
    said = []
    for i, (left, ahead, right, lm, rm) in enumerate(frames):
        t = t0 + i * HZ
        if m := guide.on_frame(left, ahead, right, t, shifts=(lm, rm)):
            said.append((round(t, 2), m.text))
    return said


def texts(said):
    return [text for _, text in said]


def test_the_open_side_is_told_after_three_frames_in_a_row():
    g = SteerGuide()
    said = play(g, [(1.0, 1.8, inf)] * 3)
    assert said == [(0.2, move_text(RIGHT))] and g.side == RIGHT
    assert texts(play(SteerGuide(), [(inf, 1.8, 1.0)] * 3)) == [move_text(LEFT)]
    m = SteerGuide().on_frame  # one or two frames: noise, nothing said
    assert m(1.0, 1.8, inf, 0.0) is None and m(1.0, 1.8, inf, 0.1) is None


def test_with_both_sides_open_the_side_with_more_room_and_on_a_tie_the_right():
    assert SteerGuide()._verdict(inf, 1.8, 3.0) == LEFT
    assert SteerGuide()._verdict(3.0, 1.8, inf) == RIGHT
    assert SteerGuide()._verdict(inf, 1.8, inf) == RIGHT
    assert SteerGuide()._verdict(None, 1.8, None) == RIGHT  # None: nothing there, as inf


def test_the_side_told_is_kept_while_it_stays_open_so_it_never_flip_flops():
    g = SteerGuide()
    play(g, [(inf, 1.8, inf)] * 3)  # a tie: right
    assert g.side == RIGHT
    # the left now has more room, and the right flickers between open and something at 2.2 m
    # (nearer than WAY_OPEN_M, not nearer than KEEP_M): still the right, nothing new said
    frames = [(inf, 1.6, 3.0), (inf, 1.6, 2.2), (inf, 1.5, inf), (inf, 1.5, 2.2)] * 10
    assert play(g, frames, t0=0.3) == [] and g.side == RIGHT
    # one or two frames of the right blocked: noise, not a change of side
    assert play(g, [(inf, 1.4, 1.0), (inf, 1.4, 1.0), (inf, 1.4, inf)] * 5, t0=4.3) == []
    assert g.side == RIGHT


def test_a_gap_narrower_than_the_device_is_blocked_and_this_guide_says_nothing():
    """Each side corridor is as wide as the device and a margin: a narrower gap never leaves one
    open. Then it is the core's stop and "Way ahead blocked, and to both sides." (WayTeller)."""
    g = SteerGuide()
    assert play(g, [(1.2, 1.8, 1.1)] * 20) == [] and g.side == 0
    assert play(g, [(nan, 1.8, nan)] * 20, t0=2.0) == [] and g.side == 0  # sides not seen
    assert play(g, [(2.2, 1.8, 2.4)] * 20, t0=4.0) == []  # nearer than 2.5 m: not open


def test_go_ahead_is_said_once_when_the_way_ahead_is_clear_again():
    g = SteerGuide()
    said = play(g, [(inf, 1.8, 1.0)] * 10 + [(inf, inf, 1.0)] * 30)
    assert texts(said) == [move_text(LEFT), GO_AHEAD]
    assert said[1][0] == 1.2  # the third clear frame
    assert g.side == 0
    # clear with no side told before: nothing to say
    assert play(SteerGuide(), [(inf, inf, inf)] * 30) == []
    # ahead past STEER_M is clear too
    assert play(SteerGuide(), [(1.0, 2.6, 1.0)] * 30) == []


def test_a_frame_whose_way_ahead_is_not_seen_changes_nothing():
    g = SteerGuide()
    play(g, [(inf, 1.8, 1.0)] * 3)
    assert play(g, [(inf, nan, inf)] * 30, t0=0.3) == [] and g.side == LEFT


def test_a_moving_obstacle_that_walks_out_of_the_way_gives_go_ahead():
    """A person ahead, the left open: move left. They step to the left out of the corridor ahead,
    into the left one: the way ahead is clear, and nothing tells the user to move into them."""
    g = SteerGuide()
    frames = [(inf, 1.8, 1.0)] * 5 + [(inf, 1.6, inf)] * 2 + [(1.4, inf, inf)] * 10
    assert texts(play(g, frames)) == [move_text(LEFT), GO_AHEAD]


def test_a_moving_obstacle_that_crosses_the_path_does_not_flip_the_advice():
    """Something crossing from right to left: the guide is told move right while it is ahead and
    on the left, and keeps it while the right stays open."""
    g = SteerGuide()
    frames = [(1.5, 1.8, inf)] * 5 + [(inf, 1.7, inf)] * 5 + [(inf, 1.6, inf)] * 5
    assert texts(play(g, frames)) == [move_text(RIGHT)]


def test_something_that_appears_on_the_side_told_changes_the_side_once():
    g = SteerGuide()
    said = play(g, [(inf, 1.8, inf)] * 3 + [(inf, 1.7, 1.2)] * 10)
    assert texts(said) == [move_text(RIGHT), move_text(LEFT)] and g.side == LEFT
    # and with both sides blocked there is no side: the core's stop
    said = play(g, [(1.0, 1.5, 1.2)] * 10, t0=2.0)
    assert said == [] and g.side == 0


def test_the_same_side_is_said_again_only_after_repeat_s():
    g = SteerGuide(repeat_s=7.0)
    said = play(g, [(inf, 1.8, 1.0)] * 100)  # 10 s
    assert said == [(0.2, move_text(LEFT)), (7.2, move_text(LEFT))]


def test_after_the_clock_goes_back_the_side_is_told_again_as_by_a_new_guide():
    """A side told at 100 s was kept with its time: after a world reset to 0 s the same obstacle
    was never told again until the new clock passed 107 s (#496)."""
    g, q = SteerGuide(repeat_s=7.0), MessageQueue()
    play(g, [(inf, 1.8, 1.0)] * 3, t0=100.0, queue=q)
    assert g.side == LEFT
    frames = [(inf, 1.8, 1.0)] * 100  # 10 s from 0 s
    assert play(g, frames, queue=q) == play(SteerGuide(repeat_s=7.0), frames)
    assert g.hint(9.9) == LEFT


def test_the_host_hint_lapses_when_the_reports_stop():
    g = SteerGuide()
    play(g, [(inf, 1.8, 1.0)] * 3)
    assert g.hint(0.3) == LEFT and g.hint(1.2) == LEFT and g.hint(1.3) == 0


def test_a_line_waiting_in_the_queue_that_is_no_longer_true_is_dropped():
    q, g = MessageQueue(), SteerGuide()
    for i in range(3):
        if m := g.on_frame(inf, 1.8, 1.0, i * HZ):
            q.push(m, i * HZ)
    assert [(m.text, m.kind) for m in q.waiting] == [(move_text(LEFT), NOTICE)]
    play(g, [(inf, inf, inf)] * 3, t0=0.3, queue=q)
    assert q.waiting == []
    # and as the side was never said, there is no "go ahead" either
    assert not any(t == GO_AHEAD for t in texts(play(g, [(inf, inf, inf)] * 5, t0=0.6, queue=q)))
    # said, then clear: the go-ahead is returned, for the caller to push
    q, g = MessageQueue(), SteerGuide()
    for i in range(3):
        if m := g.on_frame(inf, 1.8, 1.0, i * HZ):
            q.push(m, i * HZ)
    assert q.release(0.25).text == move_text(LEFT)
    assert texts(play(g, [(inf, inf, inf)] * 3, t0=0.3, queue=q)) == [GO_AHEAD]


def test_what_is_ahead_is_named_first():
    said = play(SteerGuide(), [(inf, 1.8, 1.0)] * 3, what="chair")
    assert texts(said) == ["Chair ahead, move left a little."]
    assert move_text(RIGHT) == "Obstacle ahead, move right a little."


# ---- a move of less than a corridor, the repeat at half the distance, the slow-down line


def test_a_side_whose_corridor_is_blocked_is_open_when_a_smaller_move_frees_the_way():
    """The left corridor holds the far side of a gap, but a 0.4 m move to the left gets through
    (WayReport.left_shift_m): told left, and the host gets 0.4 m. No move found: blocked, as
    before."""
    g = SteerGuide()
    said = play_shifts(g, [(1.2, 1.8, 1.0, 0.4, 0.0)] * 3)
    assert texts(said) == [move_text(LEFT)] and g.side == LEFT and g.shift == 0.4
    g = SteerGuide()
    assert play_shifts(g, [(1.2, 1.8, 1.0, 0.0, 0.0)] * 10) == [] and g.side == 0
    assert play_shifts(SteerGuide(), [(1.2, 1.8, 1.0, nan, nan)] * 10) == []  # NaN: none


def test_with_moves_both_ways_the_smaller_move_wins_and_the_side_is_kept():
    assert SteerGuide()._verdict(1.0, 1.8, 1.0, (0.6, 0.3)) == RIGHT
    assert SteerGuide()._verdict(1.0, 1.8, 1.0, (0.3, 0.6)) == LEFT
    assert SteerGuide()._verdict(inf, 1.8, inf, (0.9, 0.9)) == RIGHT  # a tie: as before
    g = SteerGuide()
    play_shifts(g, [(1.0, 1.8, 1.0, 0.3, 0.6)] * 3)
    # the right now needs less, but the left still gets round: kept, nothing new said
    assert play_shifts(g, [(1.0, 1.6, 1.0, 0.5, 0.2)] * 20, t0=0.3) == [] and g.side == LEFT
    assert g.shift == 0.5  # how far, from the latest frame


def test_the_side_is_said_again_when_what_is_ahead_has_come_to_half_the_distance():
    g = SteerGuide()
    frames = [(inf, 2.0 - 0.03 * i, 1.0) for i in range(40)]  # nearer by 0.3 m/s
    said = play(g, frames)
    assert said[0] == (0.2, move_text(LEFT))
    # told at 1.94 m; at 0.95 m (3.3 s later) it is said again, as "still ahead"
    assert said[1:] == [(3.5, move_text(LEFT, still=True))]
    assert move_text(LEFT, "chair", still=True) == "Chair still ahead, move left a little."
    # not sooner than half_s after the last line, however near
    g = SteerGuide(half_s=3.0)
    said = play(g, [(inf, 1.8, 1.0)] * 3 + [(inf, 0.6, 1.0)] * 40)
    assert [t for t, _ in said] == [0.2, 3.2]


def test_a_side_seen_but_not_yet_told_is_pending():
    g = SteerGuide()
    g.on_frame(inf, 1.8, 1.0, 0.0)
    assert g.pending(0.05) and not g.pending(2.0)  # fresh frames only
    g.on_frame(inf, 1.8, 1.0, 0.1)
    g.on_frame(inf, 1.8, 1.0, 0.2)  # told
    assert not g.pending(0.25)
    assert not SteerGuide().pending(0.0)


def test_the_side_is_heard_even_when_the_slow_down_line_was_already_being_said():
    """Two of fifteen automatic runs (#359, Gazebo): "Obstacle ahead, slowing down" went out, the
    side came 0.06 s later and waited behind it, the device moved over and the way cleared 1.6 s
    later, and the side line was dropped unsaid with its go-ahead. The queue now lets the side
    out at once when the line being said is the slow-down (the host still says it after that
    line ends), so the user hears the side and then "Way clear, go ahead."."""
    slow = "Obstacle ahead, slowing down"
    q, g = MessageQueue(), SteerGuide()
    q.push(Message(slow, Priority.WARNING, True, 10.40), 10.40)
    assert q.release(10.40).text == slow
    heard = []
    t = 10.26
    for i in range(3):  # the side, confirmed at 10.46
        if m := g.on_frame(inf, 1.9, 1.0, t + i * HZ, q):
            q.push(m, t + i * HZ)
            q.cut_short({slow}, t + i * HZ)
    t = 10.5
    while t < 14.0:  # the way clears at 12.06
        clear = t >= 12.06
        if m := g.on_frame(inf, inf if clear else 1.5, 1.0, t, q):
            q.push(m, t)
        if out := q.release(t):
            heard.append(out.text)
        t = round(t + HZ, 2)
    assert heard == [move_text(LEFT), GO_AHEAD]
    # and a line being said that the side does not supersede is not cut short
    q = MessageQueue()
    q.push(Message("Level ground", Priority.INFO, True, 0.0), 0.0)
    q.release(0.0)
    q.push(Message(move_text(LEFT), Priority.WARNING, True, 0.1, NOTICE), 0.1)
    q.cut_short({slow}, 0.1)
    assert q.release(0.2) is None


def play_stopped(guide, frames, stops, t0=0.0):
    """As play, with whether the core holds a stop at each frame."""
    said = []
    for i, ((left, ahead, right), stopped) in enumerate(zip(frames, stops, strict=True)):
        t = t0 + i * HZ
        if m := guide.on_frame(left, ahead, right, t, stopped=stopped):
            said.append((round(t, 2), m.text))
    return said


def test_way_clear_is_never_said_while_a_stop_holds_and_is_said_once_it_is_let_go():
    # Gazebo, mws2, 4 Dec: "Way clear, go ahead." under an obstacle stop, a person lying in front
    g = SteerGuide(quiet_under_stop=True)
    frames = [(inf, 1.8, 1.0)] * 10 + [(inf, inf, 1.0)] * 30
    stops = [False] * 10 + [True] * 20 + [False] * 10
    said = play_stopped(g, frames, stops)
    assert texts(said) == [move_text(LEFT), GO_AHEAD]
    assert said[1][0] == 3.0  # the first frame after the stop is let go, not before


def test_under_a_stop_a_flickering_way_does_not_repeat_the_side_or_say_go_ahead():
    # stopped at a doorway it was not lined up with, the robot heard "move right a little" and
    # "Way clear, go ahead." take turns for five minutes (Gazebo, mws2, 4 Dec)
    g = SteerGuide(quiet_under_stop=True)
    flicker = ([(1.0, 1.8, inf)] * 5 + [(1.0, inf, inf)] * 5) * 6  # 6 s, the way read in turns
    said = play_stopped(g, flicker, [True] * len(flicker))
    assert texts(said) == [move_text(RIGHT)]


def test_the_go_ahead_owed_from_under_a_stop_waits_for_a_frame_that_reads_the_way_clear():
    # komail0's review of #371: the first frame after the stop was let go read something 0.2 m
    # ahead, and the go ahead owed went out on it; nor on a frame whose way ahead is not seen
    g = SteerGuide(quiet_under_stop=True)
    frames = [(inf, 1.8, 1.0)] * 10 + [(inf, inf, 1.0)] * 20 + [(inf, 0.2, 1.0), (inf, nan, 1.0)]
    stops = [False] * 10 + [True] * 20 + [False, False]
    said = play_stopped(g, frames, stops)
    assert texts(said) == [move_text(LEFT)]
    t = 3.2
    assert g.on_frame(inf, inf, 1.0, t, stopped=False).text == GO_AHEAD


def test_by_default_the_guide_speaks_as_before_whatever_the_stop():
    """quiet_under_stop is the megabot's (steer_quiet_under_stop); without it the lines are those
    of main (komail0's review of #371: no behaviour change for other hosts)."""
    frames = [(inf, 1.8, 1.0)] * 10 + [(inf, inf, 1.0)] * 30
    assert play_stopped(SteerGuide(), frames, [True] * 40) == play(SteerGuide(), frames)


def test_a_thing_the_all_round_view_sees_on_one_side_closes_that_side():
    """The mws2 case: the front 3D camera sees the left corridor open and a move left that clears
    what it sees (0.79 m), the right corridor has litter at 2.4 m; the robot's front-low camera has
    a bottle 0.9 m ahead, 0.25 rad to the left. Left is closed, and with the right not open
    either, no side is told."""
    left, right, shifts = close_side(math.inf, 2.4, (0.79, 0.0), 0.9, 0.25)
    assert (left, right, shifts) == (0.9, 2.4, (0.0, 0.0))
    g = SteerGuide()
    for i in range(3):
        g.on_frame(left, 1.2, right, float(i), None, "", shifts)
    assert g.side != LEFT
    # on the right it closes the right, and a nearer thing already there stays
    assert close_side(math.inf, 0.5, (0.79, 0.3), 0.9, -0.25) == (math.inf, 0.5, (0.79, 0.0))
    assert close_side(math.nan, None, (0.0, 0.0), 0.9, -0.25)[1] == 0.9


def test_the_all_round_view_changes_nothing_when_far_or_without_a_bearing():
    assert close_side(math.inf, math.inf, (0.5, 0.5), 3.0, 0.3) == (math.inf, math.inf, (0.5, 0.5))
    assert close_side(1.0, 1.0, (0.5, 0.5), 0.9, math.nan) == (1.0, 1.0, (0.5, 0.5))
    assert close_side(1.0, 1.0, (0.5, 0.5), 0.9, 0.0) == (1.0, 1.0, (0.5, 0.5))
    assert close_side(1.0, 1.0, (0.5, 0.5), math.nan, 0.3) == (1.0, 1.0, (0.5, 0.5))


def test_no_go_ahead_when_no_side_was_ever_said():
    """Game, campus5, cross_r3 (5 Dec, 375.5 s): "Narrow passage, slowing down" went out; the
    corridors read a side, then the other, while that line was being said, and both lines were
    dropped as the way cleared, unsaid; "Way clear, go ahead." followed with no side ever said.
    Only the first line's being dropped was checked."""
    narrow = "Narrow passage, slowing down"
    q, g = MessageQueue(), SteerGuide()
    q.push(Message(narrow, Priority.WARNING, True, 375.52), 375.52)
    assert q.release(375.52).text == narrow  # 29 characters: said until 377.6
    heard, t = [], 375.6
    while t < 378.5:
        if t < 376.3:
            frame = (inf, 1.5, 1.0)  # left open
        elif t < 377.2:
            frame = (1.0, 1.5, inf)  # then right open
        else:
            frame = (inf, inf, inf)  # clear
        if m := g.on_frame(*frame, t, q):
            q.push(m, t)
        if out := q.release(t):
            heard.append(out.text)
        t = round(t + HZ, 2)
    assert GO_AHEAD not in heard


def test_a_person_dead_ahead_is_told_the_same_side_every_time():
    """Game takes a_r2, b_r2 and a_r5 (campus plaza, 5 Dec): a person standing dead ahead (0.01 m
    off the centre line) 2.3 to 2.9 m away, the same place each take; the side told was right in
    one take and left in the next, as the moves round them (about 0.62 m each way) differed by a
    centimetre of noise. A tie is told as the same side every time; a real difference still
    picks the smaller move."""

    def told(shifts, left=math.inf, right=math.inf):
        g = SteerGuide()
        for i in range(3):
            g.on_frame(left, 1.6, right, float(i), None, "", shifts)
        return g.side

    sides = {told((0.62, 0.63)), told((0.63, 0.62)), told((0.0, 0.0)), told((0.0, 0.0), 2.6, 2.65)}
    assert sides == {RIGHT}
    assert told((0.3, 0.7)) == LEFT and told((0.7, 0.3)) == RIGHT
    assert told((0.0, 0.0), 2.6, 3.5) == RIGHT and told((0.0, 0.0), math.inf, 1.0) == LEFT
