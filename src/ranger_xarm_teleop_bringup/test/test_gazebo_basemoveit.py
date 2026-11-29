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
MoveIt for a driven base in headless Gazebo (opt-in: ``TELEOP_TEST_GAZEBO=1``).

The simulator runs as in ``test_gazebo_base.py`` (``drive_base:=true``, cameras on), the stack
with ``base:=true reset:=true record:=true``. After a drive and a turn: every frame has one
parent and move_group plans in ``odom``, which is in the tree, with the base where the robot is;
move_group, MoveIt Servo and the session sidecar hold one semantic description; a reset plans
and executes. The box test is the regression test for Servo following move_group's planning
scene on a base path (before, Servo rejected it and saw no scene object): the same box, given in
the arm's base frame and then in ``odom`` after the drive, makes Servo slow the arm before
contact, and the teleop node releases it.

The reset and the base at rest (G-16, resetrest): a pull while the base still rolls after a
drive is refused, and a pull once it rests starts. The last tests stop the base node (it sends
its zero and leaves) so that the test is the only publisher of the base commands, then show
that a command, a motion and lost odometry each stop a reset in motion; the last of them kills
the simulator's wheel odometry, which nothing restarts. Each case records the odometry's gaps
and the real-time factor of its window.
"""

import hashlib
import json
import math
import os
import signal
import threading
import time

from base_helpers import BaseWatcher, phase, play
from geometry_msgs.msg import Twist, TwistStamped
from moveit_msgs.msg import ServoStatus
import pytest
from ranger_xarm_teleop_interfaces.msg import ArmOwner, ResetState, TeleopState
from ranger_xarm_teleop_record import metadata as md
from ranger_xarm_teleop_servo.base_rest import RestParams
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
import rclpy.time
from reset_helpers import describe, off_ready, ResetWatcher
from stack_helpers import (BODY_OBSTACLE, child_environment, INTO_BODY_START,
                           kill_gz_partition, node_pids, Process, READY, replay, start_input)
from test_mock_record import RecordProbe, wait_for_settled_graph
from tf2_msgs.msg import TFMessage

pytestmark = pytest.mark.skipif(os.environ.get('TELEOP_TEST_GAZEBO') != '1',
                                reason='set TELEOP_TEST_GAZEBO=1 to run the Gazebo tests')

MOVEIT, MOVEIT_G = 'xarm_xarm6_traj_controller', 'xarm_xarm_gripper_traj_controller'
FORWARD = (0.0, -1.0)
TURN = (1.0, 0.0)                # right stick x with the left grip held: turn in place
SIDEWAYS = (1.0, 0.0)            # left stick x: the robot's right
PULL = (0.0, 1.0)                # right stick pulled back: the reset's control
RULE = RestParams()              # the arm's rule for "at rest", which the reset node uses
COMMANDED = '; commanded'        # the reset's detail when a fresh nonzero command is the cause
# The base commands as the base node publishes them (reliable, depth 10).
CMD_QOS = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST,
                     depth=10, durability=DurabilityPolicy.VOLATILE)
OFF = off_ready([0.6, 0.2, 0.2, 0.3, -0.3, 0.4])


class TfEdges:
    """Every parent -> child seen on /tf (in a window) and /tf_static (latched, kept)."""

    def __init__(self, node):
        self.lock = threading.Lock()
        self.edges = set()
        static = QoSProfile(depth=100, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                            reliability=ReliabilityPolicy.RELIABLE)
        node.create_subscription(TFMessage, '/tf', self._add('tf'), 100)
        node.create_subscription(TFMessage, '/tf_static', self._add('static'), static)

    def _add(self, kind):
        def callback(msg):
            with self.lock:
                for t in msg.transforms:
                    self.edges.add((t.header.frame_id.lstrip('/'), t.child_frame_id.lstrip('/'),
                                    kind))
        return callback

    def window(self, seconds):
        """Return {child: {parents}} over ``seconds`` of /tf plus everything latched."""
        with self.lock:
            self.edges = {e for e in self.edges if e[2] == 'static'}
        time.sleep(seconds)
        with self.lock:
            edges = set(self.edges)
        parents = {}
        for parent, child, _ in edges:
            parents.setdefault(child, set()).add(parent)
        return parents


def roots(parents):
    frames = set(parents) | {p for ps in parents.values() for p in ps}
    return sorted(f for f in frames if f not in parents)


def planning_scene(probe):
    """Return move_group's scene (robot state, fixed-frame transforms, object names)."""
    from moveit_msgs.msg import PlanningSceneComponents
    from moveit_msgs.srv import GetPlanningScene
    client = probe.node.create_client(GetPlanningScene, '/get_planning_scene')
    try:
        assert client.wait_for_service(timeout_sec=10.0), 'no /get_planning_scene'
        request = GetPlanningScene.Request()
        request.components.components = (
            PlanningSceneComponents.ROBOT_STATE | PlanningSceneComponents.TRANSFORMS
            | PlanningSceneComponents.WORLD_OBJECT_NAMES)
        future = client.call_async(request)
        probe.wait_for(future.done, 10.0, 'the planning scene')
        return future.result().scene
    finally:
        probe.node.destroy_client(client)


def parameter(probe, node, name):
    from rcl_interfaces.srv import GetParameters
    client = probe.node.create_client(GetParameters, f'{node}/get_parameters')
    try:
        assert client.wait_for_service(timeout_sec=10.0), f'no {node}/get_parameters'
        future = client.call_async(GetParameters.Request(names=[name]))
        probe.wait_for(future.done, 10.0, f'{node} {name}')
        return future.result().values[0].string_value
    finally:
        probe.node.destroy_client(client)


def transform(probe, parent, child):
    return probe.tf_buffer.lookup_transform(parent, child, rclpy.time.Time()).transform


def yaw(q):
    return 2.0 * math.atan2(q.z, q.w)


def box_in_odom(probe, name, centre, size, heading):
    """Add a box to move_group's scene given in odom, turned by ``heading`` about z."""
    from geometry_msgs.msg import Pose
    from moveit_msgs.msg import CollisionObject, PlanningScene
    from moveit_msgs.srv import ApplyPlanningScene
    from shape_msgs.msg import SolidPrimitive
    box = CollisionObject()
    box.header.frame_id = 'odom'
    box.id = name
    box.primitives = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=list(size))]
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = centre
    pose.orientation.z, pose.orientation.w = math.sin(heading / 2), math.cos(heading / 2)
    box.primitive_poses = [pose]
    box.operation = CollisionObject.ADD
    probe._apply_scene(PlanningScene(is_diff=True), box, ApplyPlanningScene)


def rest(watch, extra=2.5, timeout=15.0):
    """Wait for ground truth at rest for 0.4 s, then ``extra`` seconds (the 2 s rule)."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        rows = watch.since('gt', time.monotonic() - 0.4)
        if rows and all(math.hypot(m.twist.twist.linear.x, m.twist.twist.linear.y) < 0.005
                        and abs(m.twist.twist.angular.z) < 0.01 for _, m in rows):
            time.sleep(extra)
            return
        time.sleep(0.1)
    raise AssertionError('the base did not come to rest by ground truth')


@pytest.fixture(scope='module')
def stack(tmp_path_factory):
    logs = tmp_path_factory.mktemp('gazebo_basemoveit')
    data = str(tmp_path_factory.mktemp('data'))
    session = 'gazebo_basemoveit_' + time.strftime('%Y%m%d-%H%M%S', time.gmtime())
    md.write_labels(data, 'test-task', 'test-operator')
    env = child_environment(offset=31)
    env['GZ_PARTITION'] = f'teleop_basemoveit_test_{os.getpid()}'
    env['GZ_IP'] = '127.0.0.1'
    sim = Process(['ros2', 'launch', 'ranger_xarm_gazebo', 'sim.launch.py', 'headless:=true',
                   'sensors:=true', 'drive_base:=true'], env, str(logs / 'sim.log'))
    probe = RecordProbe(env, moveit_controller=MOVEIT, moveit_gripper=MOVEIT_G)
    teleop = None
    try:
        watch = BaseWatcher(probe)
        resets = ResetWatcher(probe)
        tf = TfEdges(probe.node)
        probe.wait_for(lambda: probe.joint_positions() is not None, 180.0, 'joint states')
        probe.wait_for(lambda: probe.controllers().get(MOVEIT) == 'active', 120.0,
                       'the arm controller')
        probe.wait_for(lambda: watch.since('odom', 0.0) and watch.since('gt', 0.0), 120.0,
                       'odometry and ground truth of the drivable base')
        teleop = Process(['ros2', 'launch', 'ranger_xarm_teleop_bringup', 'teleop_sim.launch.py',
                          'base:=true', 'reset:=true', 'record:=true', f'record_data_dir:={data}',
                          f'record_session:={session}'], env, str(logs / 'teleop.log'))
        probe.wait_for(lambda: probe.owner_value() == ArmOwner.OWNER_MOVEIT, 120.0,
                       'the mux to report MoveIt as owner')
        probe.wait_for(lambda: probe.state() is not None
                       and probe.state().measured_tool_pose_valid, 60.0, 'the teleop state')
        probe.wait_for(lambda: resets.last() is not None and resets.last().watchdog_alive
                       and resets.last().enabled, 60.0, 'the reset node and its watchdog')
        probe.wait_for(lambda: watch.last() is not None and watch.last().enabled
                       and watch.last().at_rest, 60.0, 'the base node, enabled, base at rest')
        time.sleep(5.0)             # MoveIt Servo start-up and verification
        probe.move_to(READY, seconds=4.0)
        start_input(probe, env, logs)
        wait_for_settled_graph(probe)
        yield {'probe': probe, 'env': env, 'logs': logs, 'watch': watch, 'resets': resets,
               'tf': tf, 'session': os.path.join(data, session), 'results': {}}
    finally:
        probe.close()
        if teleop is not None:
            teleop.stop()
        sim.stop()
        kill_gz_partition(env['GZ_PARTITION'])


def test_after_a_drive_every_frame_has_one_parent_and_move_group_plans_in_odom(stack):
    probe, watch, tf = stack['probe'], stack['watch'], stack['tf']
    before = tf.window(5.0)
    assert not {c: p for c, p in before.items() if len(p) > 1}
    play(stack, 'drive', [phase(0.4), phase(5.5, grip=True, left=FORWARD), phase(1.0),
                          phase(2.2, grip=True, right=TURN), phase(1.0)])
    rest(watch)
    parents = tf.window(5.0)
    assert not {c: p for c, p in parents.items() if len(p) > 1}, 'a frame with two parents'
    assert roots(parents) == ['odom'], roots(parents)
    base = transform(probe, 'odom', 'base_footprint')
    assert math.hypot(base.translation.x, base.translation.y) > 0.5, 'the base did not drive'
    heading = yaw(base.rotation)
    heading = math.atan2(math.sin(heading), math.cos(heading))
    assert abs(math.degrees(heading)) > 20.0, 'the base did not turn'
    stack['results']['moved'] = True                        # the later tests need the drive
    scene = planning_scene(probe)
    # Each fixed-frame transform of the scene is given to the planning frame (on main: world).
    frames = {t.child_frame_id for t in scene.fixed_frame_transforms}
    assert frames == {'odom'}, frames
    joints = scene.robot_state.multi_dof_joint_state
    assert list(joints.joint_names) == ['virtual_joint'] and joints.header.frame_id == 'odom'
    planar = joints.transforms[0]
    assert math.hypot(planar.translation.x - base.translation.x,
                      planar.translation.y - base.translation.y) < 0.005
    turn = yaw(planar.rotation) - yaw(base.rotation)
    assert abs(math.atan2(math.sin(turn), math.cos(turn))) < math.radians(0.5)


def test_move_group_servo_and_the_sidecar_hold_one_semantic_description(stack):
    probe = stack['probe']
    move_group = parameter(probe, '/move_group', 'robot_description_semantic')
    servo = parameter(probe, '/servo_node', 'robot_description_semantic')
    assert move_group == servo
    assert '<virtual_joint name="virtual_joint" type="planar" parent_frame="odom"' in servo
    with open(os.path.join(stack['session'], 'session.json'), encoding='utf-8') as handle:
        recorded = json.load(handle)['robot']['semantic_sha256']
    assert recorded == hashlib.sha256(servo.encode()).hexdigest()


def test_a_reset_after_driving_plans_and_executes(stack):
    probe, resets = stack['probe'], stack['resets']
    assert stack['results'].get('moved'), 'needs the drive of the first test'
    probe.move_to(OFF, seconds=4.0)
    rest(stack['watch'])
    before = resets.count()
    start, _, _ = play(stack, 'reset', [phase(0.5), phase(14.0, right=(0.0, 1.0)), phase(0.5)])
    arrived = resets.first(start, ResetState.STATE_ARRIVED, ResetState.REASON_REACHED,
                           after=before)
    assert arrived is not None, [(s.state, s.reason) for _, s in resets.since(start, before)]
    q = probe.joint_positions()
    assert max(abs(a - b) for a, b in zip(q, READY)) < 0.02


def approach(stack, name):
    """Pull slowly toward the box (clutch_into_body_slow); return the teleop states."""
    probe = stack['probe']
    probe.disarm()
    probe.move_to(INTO_BODY_START)
    start = time.monotonic()
    process = replay(stack['env'], 'clutch_into_body_slow', str(stack['logs'] / f'{name}.log'))
    assert process.wait(90.0) == 0, process.output()
    time.sleep(1.0)
    states = probe.states_since(start)
    probe.disarm()
    return states


def slowed_then_released(states):
    """Assert Servo slowed the arm before contact and the teleop node released it."""
    engaged = [s for s in states if s.clutch_engaged]
    assert len(engaged) > 60, 'the clutch did not stay engaged'
    # servo_status is the latest code received: the first engaged states can carry the code
    # of the previous engagement, until Servo reports again.
    since = next((i for i, s in enumerate(states)
                  if s.clutch_engaged and s.servo_status == ServoStatus.NO_WARNING), None)
    assert since is not None, 'MoveIt Servo never reported while engaged'
    fresh = states[since:]
    slowed = next((i for i, s in enumerate(fresh) if s.clutch_engaged
                   and s.servo_status == ServoStatus.DECELERATE_FOR_COLLISION), None)
    assert slowed is not None, 'MoveIt Servo never slowed the arm for the box'
    assert not any(s.servo_status == ServoStatus.HALT_FOR_COLLISION for s in fresh)
    released = next((i for i, s in enumerate(fresh)
                     if s.hold_reason == TeleopState.HOLD_SERVO_HALTED), None)
    assert released is not None and released > slowed, 'the teleop node did not release'
    return fresh[released].measured_tool_pose.position.x


def test_a_box_given_in_the_arms_frame_slows_the_arm_and_it_is_released(stack):
    probe = stack['probe']
    name, centre, size = BODY_OBSTACLE
    probe.scene_box(name, centre, size)               # in xarm_link_base
    time.sleep(1.5)
    try:
        stack['results']['arm_frame_x'] = slowed_then_released(approach(stack, 'box_arm'))
    finally:
        probe.remove_scene_box(name)


def test_the_same_box_given_in_odom_after_the_drive_does_the_same(stack):
    """Servo and move_group place the base where the robot is, away from the odom origin."""
    probe = stack['probe']
    assert stack['results'].get('moved'), 'needs the drive of the first test'
    name, centre, size = BODY_OBSTACLE
    probe.move_to(INTO_BODY_START)
    arm = transform(probe, 'odom', 'xarm_link_base')
    heading = yaw(arm.rotation)
    c, s = math.cos(heading), math.sin(heading)
    in_odom = (arm.translation.x + c * centre[0] - s * centre[1],
               arm.translation.y + s * centre[0] + c * centre[1],
               arm.translation.z + centre[2])
    box_in_odom(probe, name + '_odom', in_odom, size, heading)
    time.sleep(1.5)
    try:
        x = slowed_then_released(approach(stack, 'box_odom'))
    finally:
        probe.remove_scene_box(name + '_odom', frame='odom')
    if 'arm_frame_x' in stack['results']:
        assert abs(x - stack['results']['arm_frame_x']) < 0.003, (x, stack['results'])


# ---- the reset and the base at rest (G-16, resetrest) ----


def figures(stack, t0, t1=None):
    """Return the odometry's largest gap and late count, and the real-time factor, in [t0, t1]."""
    t1 = time.monotonic() if t1 is None else t1
    odom = [(w, m) for w, m in stack['watch'].since('odom', t0) if w <= t1]
    if len(odom) < 2:
        return f'odometry: {len(odom)} samples in the window'
    walls = [w for w, _ in odom]
    gaps = [b - a for a, b in zip(walls, walls[1:])]
    sim = [m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec for _, m in odom]
    rtf = (sim[-1] - sim[0]) / (walls[-1] - walls[0])
    text = (f'odometry gap max {1e3 * max(gaps):.0f} ms, over {RULE.fresh_s:g} s: '
            f'{sum(g > RULE.fresh_s for g in gaps)}; real-time factor {rtf:.2f}')
    with open(os.path.join(str(stack['logs']), 'resetrest_figures.txt'), 'a',
              encoding='utf-8') as handle:
        handle.write(f"{os.environ.get('PYTEST_CURRENT_TEST', '?')}: {text}\n")
    return text


def still(m):
    t = m.twist.twist
    return (math.hypot(t.linear.x, t.linear.y) <= RULE.linear_mps
            and abs(t.angular.z) <= RULE.turn_rps)


def at_rest_for_the_reset(stack, timeout=10.0):
    """
    Wait until the reset node's own reading must say "at rest", without racing it.

    First the base node's reading (``BaseState.at_rest``), then this test's own odometry: no
    arrival gap over ``fresh_s`` and every sample still, over ``window_s + fresh_s``. The reset
    node gets the same samples, later by its delivery delay only: within ``fresh_s`` its window
    is full by then; beyond it, its odometry is stale by its own rule (refused as unknown, a
    late-odometry fault this module reports with its figures), never a race between two nodes
    reaching "at rest" in the same cycle.
    """
    watch = stack['watch']
    stack['probe'].wait_for(lambda: watch.last() is not None and watch.last().at_rest, timeout,
                            'the base node to read the base at rest')
    span = RULE.window_s + RULE.fresh_s

    def settled():
        now = time.monotonic()
        odom = watch.since('odom', now - span)
        walls = [now - span] + [w for w, _ in odom] + [now]
        return (bool(odom) and all(still(m) for _, m in odom)
                and max(b - a for a, b in zip(walls, walls[1:])) <= RULE.fresh_s)
    stack['probe'].wait_for(settled, timeout, 'the odometry still and fresh over the window')


def off_the_posture(stack):
    """Disarmed (armed outranks the base), the arm off the posture (so a start plans)."""
    probe = stack['probe']
    probe.disarm()
    probe.move_to(OFF, seconds=4.0)
    rest(stack['watch'], extra=0.5)


def joints_moved(probe, q0):
    return max(abs(a - b) for a, b in zip(probe.joint_positions(), q0))


@pytest.mark.parametrize('name, how', [('forward', {'left': FORWARD}),
                                       ('sideways', {'left': SIDEWAYS}),
                                       ('turn', {'right': TURN})])
def test_a_pull_while_the_base_still_rolls_is_refused_and_a_pull_at_rest_starts(stack, name, how):
    """
    The grip released and the stick pulled in the next frame, the base still rolling.

    The rule reads the base moving for at least 0.48 s of wall time after the zero (measured in
    simulation on this stack), and the refusal latches at the press cycle, so the refusal does
    not depend on the simulator's speed. The second pull waits as ``at_rest_for_the_reset``
    says.
    """
    probe, resets = stack['probe'], stack['resets']
    off_the_posture(stack)
    q0 = probe.joint_positions()
    before = resets.count()
    phases = [phase(0.4), phase(2.0, grip=True, **how), phase(2.0, right=PULL), phase(0.5)]
    start, _, _ = play(stack, f'roll_{name}', phases)
    _, refused = resets.wait(start, ResetState.STATE_REFUSED, 10.0, after=before)
    fig = figures(stack, start)
    assert refused.reason == ResetState.REASON_BASE_MOVING, f'{describe(refused)}; {fig}'
    assert not resets.goals_since(start), 'a goal went out while the base rolled'
    assert not resets.first(start, ResetState.STATE_PLANNING), 'it planned'
    assert joints_moved(probe, q0) < 0.005, 'the arm moved'
    at_rest_for_the_reset(stack)
    before = resets.count()
    pull = [phase(0.4), phase(1.5, right=PULL), phase(0.5)]
    again, _, _ = play(stack, f'roll_{name}_again', pull)
    planned = resets.first(again, ResetState.STATE_PLANNING)
    fig = figures(stack, again)
    assert planned is not None, (
        f'no start at rest: {[describe(s) for _, s in resets.since(again)][-3:]}; {fig}')
    ends = (ResetState.STATE_STOPPED, ResetState.STATE_ARRIVED)
    stack['probe'].wait_for(lambda: any(s.state in ends for _, s in resets.since(again, before)),
                            20.0, 'the reset to end')
    end = next(s for _, s in resets.since(again, before) if s.state in ends)
    assert end.reason in (ResetState.REASON_RELEASED, ResetState.REASON_REACHED), (
        f'{describe(end)}; {fig}')


def base_node_gone(stack):
    """Stop the base node (SIGINT: its zero, then it leaves); the test then commands alone."""
    if stack['results'].get('base_node_gone'):
        return
    probe, watch = stack['probe'], stack['watch']
    environ = f"GZ_PARTITION={stack['env']['GZ_PARTITION']}"
    pids = node_pids('base_node', environ=environ)
    assert len(pids) == 1, pids
    t = time.monotonic()
    os.kill(pids[0], signal.SIGINT)
    probe.wait_for(lambda: not node_pids('base_node', environ=environ), 10.0,
                   'the base node to leave')
    probe.wait_for(lambda: not probe.node.get_publishers_info_by_topic('/cmd_vel')
                   and not probe.node.get_publishers_info_by_topic('/teleop/base/cmd_vel'),
                   10.0, 'no publisher of the base commands')
    cmds = watch.commands(t)
    assert not cmds or cmds[-1][1:] == (0.0, 0.0, 0.0), cmds[-3:]
    stack['twist'] = probe.node.create_publisher(Twist, '/cmd_vel', CMD_QOS)
    stack['stamped'] = probe.node.create_publisher(TwistStamped, '/teleop/base/cmd_vel', CMD_QOS)
    me = probe.node.get_name()

    def matched(publisher, topic, nodes):
        others = {i.node_name for i in probe.node.get_subscriptions_info_by_topic(topic)}
        return nodes <= others and publisher.get_subscription_count() >= len(others)
    probe.wait_for(lambda: matched(stack['twist'], '/cmd_vel', set())
                   and len({i.node_name for i in probe.node.get_subscriptions_info_by_topic(
                       '/cmd_vel')} - {me}) > 0
                   and matched(stack['stamped'], '/teleop/base/cmd_vel',
                               {'reset_node', 'teleop_servo'}), 10.0,
                   "the base's controller, the arm's and the reset's nodes to match")
    stack['results']['base_node_gone'] = True


def reset_in_motion(stack, name):
    """Start a reset (a long hold) and wait until it moves; return (start, before, replay)."""
    resets = stack['resets']
    off_the_posture(stack)
    at_rest_for_the_reset(stack)
    before = resets.count()
    start, _, process = play(stack, name, [phase(0.4), phase(14.0, right=PULL), phase(0.5)],
                             wait=False)
    resets.wait(start, ResetState.STATE_MOVING, 20.0)
    return start, before, process


def send(publisher, make, seconds, period=0.02):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        publisher.publish(make())
        time.sleep(period)


def stop_of(stack, start, reason, process):
    """Wait for the stop with ``reason``, then for its end (goal ended, joints at rest)."""
    resets = stack['resets']
    _, first = resets.wait(start, ResetState.STATE_STOPPING, 5.0)
    fig = figures(stack, start)
    assert first.reason == reason, f'{describe(first)}; {fig}'
    stack['probe'].wait_for(lambda: resets.last().state == ResetState.STATE_STOPPED, 20.0,
                            f'the stop to end (goal ended, joints at rest); {fig}')
    process.wait(30.0)
    return first


def test_a_base_command_during_a_reset_stops_it(stack):
    """A fresh nonzero /teleop/base/cmd_vel, the base itself still: stopped, "commanded"."""
    base_node_gone(stack)
    start, _, process = reset_in_motion(stack, 'reset_commanded')

    def forward():
        msg = TwistStamped()
        msg.twist.linear.x = 0.1
        return msg
    send(stack['stamped'], forward, 0.5)
    stack['stamped'].publish(TwistStamped())
    first = stop_of(stack, start, ResetState.REASON_BASE_MOVED, process)
    assert COMMANDED in first.reason_text, describe(first)        # the detail, not the reason
    moved = [m for w, m in stack['watch'].since('gt', start) if not still(m)]
    assert not moved, 'the base moved: only the stamped command was sent'


def test_the_base_moved_during_a_reset_stops_it(stack):
    """/cmd_vel alone (as another driver would): the base moves, odometry shows it."""
    base_node_gone(stack)
    start, _, process = reset_in_motion(stack, 'reset_moved')

    def forward():
        msg = Twist()
        msg.linear.x = 0.1
        return msg
    send(stack['twist'], forward, 0.5)
    stack['twist'].publish(Twist())
    first = stop_of(stack, start, ResetState.REASON_BASE_MOVED, process)
    assert COMMANDED not in first.reason_text and 'base moving; odometry' in first.reason_text, (
        describe(first))
    rest(stack['watch'], extra=0.5)


def test_lost_odometry_during_a_reset_stops_it_and_then_refuses(stack):
    """Runs last: the simulator's wheel odometry is killed; nothing restarts it."""
    base_node_gone(stack)
    resets = stack['resets']
    start, _, process = reset_in_motion(stack, 'reset_odometry_lost')
    environ = f"GZ_PARTITION={stack['env']['GZ_PARTITION']}"
    pids = node_pids('wheel_odometry.py', environ=environ)
    assert len(pids) == 1, pids
    os.kill(pids[0], signal.SIGKILL)
    stop_of(stack, start, ResetState.REASON_BASE_LOST, process)
    assert not node_pids('wheel_odometry.py', environ=environ), 'the odometry was restarted'
    before = resets.count()
    pull = [phase(0.4), phase(1.5, right=PULL), phase(0.5)]
    again, _, _ = play(stack, 'pull_without_odometry', pull)
    _, refused = resets.wait(again, ResetState.STATE_REFUSED, 10.0, after=before)
    assert refused.reason == ResetState.REASON_BASE_UNKNOWN, describe(refused)
