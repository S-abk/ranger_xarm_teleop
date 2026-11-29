# Copyright 2026 Shuaib Olanrewaju
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
The reset with base driving on (G-19, G-16).

Refused while the left grip is held; no turn pulls; and only with the base at rest by the
reset's own reading, stopped when it leaves rest (resetrest).
"""

from dataclasses import fields, replace
from types import SimpleNamespace as NS

import pytest
from ranger_xarm_teleop_servo import base_rest as br
from ranger_xarm_teleop_servo import reset as rs
from ranger_xarm_teleop_servo.session import OWNER_TELEOP
from test_reset import check_stopping, finish_stop, Rig

STICK_X = rs.STICK_X_AXIS


def joy(stick=0.0, x=0.0, left_grip=False):
    axes = [0.0] * 8
    axes[rs.STICK_AXIS], axes[STICK_X] = stick, x
    buttons = [0] * 10
    buttons[rs.LEFT_GRIP_BUTTON] = int(left_grip)
    return NS(axes=axes, buttons=buttons)


def press(rig, stick=1.0, x=0.0, left_grip=False, seconds=0.6):
    rig.hold(0.1, 0.0)                              # released first
    goal = None
    for _ in range(int(round(seconds / 0.02))):
        goal = rig.step(stick, joy_msg=joy(stick, x, left_grip)) or goal
    return goal


def test_the_sample_carries_the_left_grip_and_the_sticks_x():
    status = NS(session_id=1, seq=1, xr_time_ms=1000.0)
    s = rs.sample_of(status, joy(0.9, -0.4, True), 1.0)
    assert s.left_grip and s.stick_x == pytest.approx(-0.4) and s.stick == pytest.approx(0.9)


def test_with_base_driving_on_the_left_grip_refuses_the_reset():
    rig = Rig(base_driving=True)
    goal = press(rig, left_grip=True)
    assert goal is None and not rig.sent
    assert rig.r.state == rs.REFUSED and rig.r.reason == rs.BASE_DRIVE, rig.r.reason_text()


def test_with_base_driving_on_a_turn_is_not_a_pull():
    rig = Rig(base_driving=True)
    assert press(rig, stick=0.85, x=0.9) is None and not rig.sent
    assert rig.r.state == rs.IDLE
    assert press(rig, stick=1.0, x=0.3) is not None       # the pull dominates: a reset


def test_with_base_driving_off_the_reset_is_as_it_was():
    """INV-7: the left grip and the stick's x change nothing."""
    rig = Rig()
    assert press(rig, stick=0.85, x=0.9, left_grip=True) is not None


# ---- G-16: the base at rest, judged by the reset's own reading (resetrest) ----

REST = rs.BaseView(state=br.AT_REST, speed=0.0, turn=0.0, age=0.01)
MOVING = rs.BaseView(state=br.MOVING, restart=br.RESTART_MOTION, speed=0.15, turn=0.0, age=0.01)
COMMANDED = rs.BaseView(state=br.MOVING, commanded=True, speed=0.0, turn=0.0, age=0.01)
GAP = rs.BaseView(state=br.MOVING, restart=br.RESTART_GAP, gap_s=0.29, speed=0.0, turn=0.0,
                  age=0.01)
STALE = rs.BaseView(state=br.UNKNOWN, speed=0.0, turn=0.0, age=0.35)
NEVER = rs.BaseView(state=br.UNKNOWN)
NOT_AT_REST = [(MOVING, rs.BASE_MOVING, rs.BASE_MOVED), (COMMANDED, rs.BASE_MOVING, rs.BASE_MOVED),
               (GAP, rs.BASE_UNKNOWN, rs.BASE_LOST), (STALE, rs.BASE_UNKNOWN, rs.BASE_LOST),
               (NEVER, rs.BASE_UNKNOWN, rs.BASE_LOST), (None, rs.BASE_UNKNOWN, rs.BASE_LOST)]
IDS = ['moving', 'commanded', 'gap', 'stale', 'no_odometry', 'no_view']


def press_cycles(rig, view_at=None, view=None, cycles=40):
    """Release, then pull and hold; the base is ``view`` at cycle ``view_at`` only."""
    rig.hold(0.1, 0.0)
    goal, sent_at = None, None
    for k in range(cycles):
        base = view if k == view_at else REST
        got = rig.step(1.0, joy_msg=joy(1.0), base=base)
        if got is not None and goal is None:
            goal, sent_at = got, k
    return goal, sent_at


def test_with_base_driving_on_no_base_view_refuses():
    """The default is fail-closed: a World made without a view of the base refuses (unknown)."""
    rig = Rig(base_driving=True)
    given = {f.name: getattr(rig.world, f.name) for f in fields(rs.World) if f.name != 'base'}
    rig.world = rs.World(**given)                   # the base left to the World's default
    assert press(rig) is None and not rig.sent
    assert rig.r.state == rs.REFUSED and rig.r.reason == rs.BASE_UNKNOWN, rig.r.reason_text()


LAST = press_cycles(Rig(base_driving=True))[1]        # the cycle that sends the goal


def test_at_rest_throughout_sends_the_goal_at_the_end_of_the_dwell():
    goal, sent_at = press_cycles(Rig(base_driving=True))
    assert goal is not None and sent_at == LAST and LAST >= 20     # a full 0.5 s dwell


@pytest.mark.parametrize('view, refusal, _stop', NOT_AT_REST, ids=IDS)
@pytest.mark.parametrize('when', ['press', 'mid_dwell', 'last_cycle'])
def test_a_base_not_at_rest_at_any_cycle_of_the_dwell_refuses(view, refusal, _stop, when):
    """INV-1: at the press, during the dwell or at the cycle that would send: refused."""
    rig = Rig(base_driving=True)
    count = rig.r.event_count
    at = {'press': 0, 'mid_dwell': LAST // 2, 'last_cycle': LAST}[when]
    goal, _ = press_cycles(rig, view_at=at, view=view)
    assert goal is None and not rig.sent
    assert rig.r.state == rs.REFUSED and rig.r.reason == refusal, rig.r.reason_text()
    assert rig.r.event_count == count + 1 and rig.r.last_event == rs.EVENT_REFUSED
    assert rig.r.reason_text().startswith(rs.REASON_TEXT[refusal] + ' (')   # the base's words


def test_refused_then_held_never_starts_and_a_new_pull_at_rest_does():
    rig = Rig(base_driving=True)
    press_cycles(rig, view_at=0, view=MOVING)
    assert rig.r.reason == rs.BASE_MOVING
    for _ in range(60):                             # held on, the base at rest: no start
        assert rig.step(1.0, joy_msg=joy(1.0), base=REST) is None
    assert rig.r.state == rs.REFUSED
    goal, _ = press_cycles(rig)                     # released and pulled again
    assert goal is not None


@pytest.mark.parametrize('view', [MOVING, STALE], ids=['moving', 'stale'])
def test_the_left_grip_and_the_world_are_named_before_the_base(view):
    """INV-7 and the order: the left grip first, the world's refusals next, the base last."""
    rig = Rig(base_driving=True)
    rig.hold(0.1, 0.0)
    for _ in range(30):
        rig.step(1.0, joy_msg=joy(1.0, left_grip=True), base=view)
    assert rig.r.reason == rs.BASE_DRIVE
    rig = Rig(base_driving=True)
    rig.hold(0.1, 0.0)
    for _ in range(30):
        rig.step(1.0, joy_msg=joy(1.0), base=view, armed=True, owner=OWNER_TELEOP)
    assert rig.r.reason == rs.ARMED


def test_with_base_driving_off_a_base_view_is_never_read():
    """INV-4: off, whatever the World says of the base, the reset is as it was."""
    rig = Rig()
    rig.world = replace(rig.world, base=MOVING)
    assert press(rig) is not None


@pytest.mark.parametrize('view, _refusal, stop', NOT_AT_REST, ids=IDS)
@pytest.mark.parametrize('phase', ['planning', 'moving'])
def test_a_base_leaving_rest_stops_the_motion(view, _refusal, stop, phase):
    """INV-2: planning or moving, the base not at rest stops it through the stop path."""
    rig = Rig(base_driving=True)
    if phase == 'planning':
        goal = rig.press_to_goal()
        rig.r.on_goal_answer(rig.now, goal, True)
    else:
        goal = rig.moving()
    rig.step(1.0, base=view)
    check_stopping(rig, goal, stop)
    assert rig.r.reason_text() == f'{rs.REASON_TEXT[stop]} ({rs.base_words(view)})'
    finish_stop(rig, goal)
    rig.hold(1.3, 1.0, base=REST)                   # held on: no resume
    assert rig.r.state == rs.STOPPED and rig.r.reason == stop and not rig.r.goal_out


def test_a_release_or_teleop_armed_keeps_its_reason_with_the_base_moving():
    rig = Rig(base_driving=True)
    goal = rig.moving()
    rig.step(0.0, base=MOVING)
    check_stopping(rig, goal, rs.RELEASED)
    rig = Rig(base_driving=True)
    goal = rig.moving()
    rig.step(1.0, base=MOVING, armed=True, owner=OWNER_TELEOP)
    check_stopping(rig, goal, rs.TELEOP_ARMED)


def test_a_stall_named_base_lost_is_renamed_heartbeat_late_and_keeps_the_odometry_words():
    rig = Rig(base_driving=True)
    goal = rig.moving()
    rig.step(1.0, base=STALE)
    assert rig.r.reason == rs.BASE_LOST
    rig.step(1.0, base=STALE, watchdog_goal=goal)
    assert rig.r.reason == rs.HEARTBEAT_LATE and rig.r.last_event_reason == rs.HEARTBEAT_LATE
    assert 'odometry stale for 0.35 s' in rig.r.reason_text()


def test_a_base_moved_stop_keeps_its_reason_when_the_watchdog_cancels_too():
    rig = Rig(base_driving=True)
    goal = rig.moving()
    rig.step(1.0, base=MOVING)
    rig.step(1.0, base=MOVING, watchdog_goal=goal)
    assert rig.r.reason == rs.BASE_MOVED


# Condition 2: the verdict of base_rest.motion() alone decides; the cause only names it.
CAUSES = [{}, {'restart': br.RESTART_MOTION}, {'restart': br.RESTART_GAP, 'gap_s': 0.3},
          {'restart': 'nonsense'}, {'restart': br.RESTART_GAP, 'gap_s': None},
          {'commanded': True}, {'commanded': True, 'restart': br.RESTART_GAP, 'gap_s': 0.3}]


@pytest.mark.parametrize('state', [br.MOVING, br.UNKNOWN, 7, -1])
@pytest.mark.parametrize('cause', CAUSES)
def test_every_state_but_rest_refuses_and_stops_whatever_the_cause(state, cause):
    view = rs.BaseView(state=state, **cause)
    assert rs.base_refusal(view) in (rs.BASE_MOVING, rs.BASE_UNKNOWN)
    assert rs.base_fault(view) in (rs.BASE_MOVED, rs.BASE_LOST)
    assert rs.base_words(view)


@pytest.mark.parametrize('cause', CAUSES)
def test_at_rest_neither_refuses_nor_stops_whatever_the_cause(cause):
    view = rs.BaseView(state=br.AT_REST, **cause)
    assert rs.base_refusal(view) == rs.NONE and rs.base_fault(view) == rs.NONE


def test_a_gap_is_named_odometry_and_motion_or_a_command_is_named_moving():
    assert rs.base_fault(GAP) == rs.BASE_LOST and rs.base_refusal(GAP) == rs.BASE_UNKNOWN
    assert rs.base_fault(COMMANDED) == rs.BASE_MOVED
    both = rs.BaseView(state=br.MOVING, commanded=True, restart=br.RESTART_GAP, gap_s=0.3)
    assert rs.base_fault(both) == rs.BASE_MOVED                     # a command is motion
    assert 'odometry stale for 0.29 s broke its stillness' in rs.base_words(GAP)


def test_a_command_is_not_described_as_a_window_not_yet_full():
    view = rs.BaseView(state=br.MOVING, commanded=True, restart=br.RESTART_MOTION, speed=0.0,
                       turn=0.0, age=0.01)
    words = rs.base_words(view)
    assert words.endswith('; commanded') and 'not yet still' not in words
