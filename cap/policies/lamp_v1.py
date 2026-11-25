"""Code-as-Policies controller for the FurnitureBench task `lamp` (FurnitureRLSimEnv, state observations) -- version 1.

v0 (lamp_v0.py) was written without the simulator and scored 24/32 zero-shot. v1 is v0 debugged on development scenes
(random scenes, seeds 1-3): 32/32 on seed 1, 126/128 on seed 2, 128/128 on seed 3.

Usage:  python -m cap.run lamp lamp_v1 --max-steps 1000 [--kw '{"hood_grasp": "wall"}']
Every number in DEFAULTS can be overridden through --kw (unknown keys raise). robot.notes carries per-episode
measurements (grasp widths, brace pose, insertion state, per-stroke screw log, final relative poses).

CHANGES FROM v0 (each from a failure seen in the simulator)
 * Bulb pick: no separate "unpin" waypoint. Once released from the env's pin the bulb rocks on the table by centimetres
   within a second, so it was found displaced, grasped off-centre (width < 58 mm) and then swung in the hand. Now the
   gripper comes down the approach axis onto a point of the bulb axis just inside the pin box, so the bulb is released
   only when the open fingers already cage the globe; it then follows the measured globe centre and closes at once.
   (Every grasp is then 60 mm wide and held: hold_pitch 32.5 +- 0.3 deg in 160 episodes.)
 * Screw grasp 54 mm up the bulb axis instead of 40: the pads must stay above the equator of the globe (38 mm). At the
   equator, closing on the partly threaded bulb levered it upwards and threw bulb and base off the table.
 * While turning, the TCP is held on the axis of the base as recorded when it was braced (plus 1.5 mm towards the
   corner), not on the currently measured base axis: following the measurement let the base turn and walk away
   (base drift 130 mm / 39 deg on average in v0, 0.9 mm / 0.3 deg now).
 * Base brace: the pushes stop when the measured base stalls, not when the hand stalls (the hand slid 8 mm on).
 * Goal test with 5 mm on every axis (sim_config overrides the 10/5/10 mm of config.py).
 * Forward pitch of the gripper limited to 36 deg (joint 6); heading alignment also for a bulb whose globe points at
   the robot; a swung bulb (rare now) is handled by unlean / flip_lean instead of the v0 probing.

======================================================================================================================
PLAN (stage names as passed to robot.stage; budget in control steps, 10 Hz, 1000 available)
======================================================================================================================
 1. base_approach / base_grasp / base_carry / base_brace                                                    ~ 90 steps
      Grasp the base from above by its square top plate (56 mm across, gripper yaw aligned with the plate, which is yawed
      ~38 deg at reset), turn it square to the fixture, carry it (lifted 4 mm) to a corner of the U-shaped fixture and push
      it against the front bar and then against the side bar until the motion stalls. Release.
 2. bulb_unpin / bulb_grasp / bulb_lift / bulb_upright / bulb_over_socket / bulb_insert / bulb_release      ~ 170 steps
      The env teleports the bulb back to its rest pose every physics step until the TCP has once been within 3 cm of the
      bulb ORIGIN on every base axis (see "pin" below); the approach is laid out so that this happens only when the
      open fingers are already around the globe (see CHANGES). Grasp the GLOBE (a 60 mm sphere, centre 38 mm from the origin) with the fingers closing horizontally across it
      and the approach axis leaning back (hand beyond the bulb, fingertips towards the stem) by `bulb_lean_deg` = 57 deg
      from the normal of the bulb axis, and lift. Two cases, told apart by the measured bulb axis after the lift:
        held  (axis still > 30 deg from vertical): yaw the bulb into the radial plane of the arm, then pitch the gripper
              about the grasp centre until the bulb is upright WHILE carrying it to the socket; the gripper ends pitched
              90 - 57 = 33 deg forward. That is what the lean is for: with a grasp normal to the axis the gripper would
              have to end horizontal, which is beyond joint 6 and puts the wrist into the table; the collar cannot be
              grasped with a lean because the palm would hit the globe.
        swung (the bulb hangs stem-down between the pads by itself): bring the gripper to straight down in 25 deg steps,
              checking that the bulb does not come along, then carry.
      Either way the bulb axis is then servoed to vertical on its measured pose, the measured stem tip is servoed over
      the measured socket mouth, and the bulb is lowered until the thread starts touch (bulb origin 81 mm above the
      base origin) or the descent stalls; release; check that the bulb is standing in the socket (else pick it up again).
 3. screw_approach / screw_grasp / screw_turn / screw_release / screw_windback                        ~ 70 steps / stroke
      Regrasp the globe from straight above (gripper down), and screw with strokes of up to ~309 deg: before a stroke
      joint 7 is wound back to one end of its range, the stroke turns to the other end, the gripper opens and winds back
      in place. While turning, the TCP is held on the measured axis of the base (this pins the base centre: a square
      whose centre is pinned and one side lies against a wall cannot rotate) and is commanded `screw_press` below the
      measured grasp point so the bulb is pushed down and followed as it descends. Stops as soon as the base-bulb goal
      test (re-implemented below from the task definition, never from the reward) holds, when two strokes in a row give
      no rotation of the bulb, or at `screw_deadline`.
 4. hood_approach / hood_grasp / hood_lift / hood_over_bulb / hood_lower / hood_release                    ~ 120 steps
      The hood stands upright on the table in its assembled orientation (narrow end up). Grasp it from above across the
      outside of its top rim (61 mm), lift it clear of the bulb, servo the measured hood origin over the lamp axis, lower
      until it stops descending (its inner cone sits on the bulb globe), release.
      Alternative `hood_grasp="wall"`: pinch the 4.6 mm wall at the rim (what the upstream scripted policy does) and drop
      the hood from ~2 cm.

======================================================================================================================
GEOMETRY (how it was obtained: vertex / area-sampled cross-sections of mesh/lamp/*.obj, furniture/lamp.py, config.py,
          the Franka URDF, cap/notes/probe_lamp.txt)
======================================================================================================================
 Frames. Base and hood: local +y points DOWN at reset (R column y = (0,0,-1)); "up" of both is -y. Bulb: local +y points
 from the screw stem to the glass globe; at reset it lies on the table, axis ~(0.92, 0.37, 0.15) (globe away from the
 robot, tilted up 8.6 deg), origin 24 mm above the table.
 Base (105 g at the env's density of 600): square foot +-42.35 mm, 9.5 mm thick; pyramid; neck r 16-21 mm; square top plate
   +-27.6 mm (55 mm across), 6.3 mm thick, top face 45.8 mm above the origin = 62.8 mm above the table. Socket: bore
   r 12.5 mm from the top face, internal thread crest r 11.2 mm from 6.4 mm to 25 mm depth, floor at 31 mm depth.
 Bulb (42 g, hollow, centroid at the origin): stem y -53..-22.7 mm, plain cylinder r 10.0 mm with an external thread
   (crest r 12.2 mm) over y -41.8..-23.6 mm; collar r 22.4 mm over y -22.7..+13.5 mm; globe ~sphere r 30 mm centred at
   y = +38 mm, top at +68 mm.
 Thread: single start, pitch 9.4 mm, RIGHT-HANDED in both meshes (crest height vs polar angle), ~1.9 turns on the bulb.
   => tightening = clockwise seen from above = EE yaw decreasing (`screw_dir` = -1; the upstream FSM also turns -95 deg).
   Radial clearance stem/thread-crest 1.2 mm, stem/bore 2.5 mm: the tip must be within ~2 mm of the socket axis.
 Assembled base-bulb pose (lamp.py): bulb origin at base y = -67.8 mm, relative rotation Rz(pi). Fully seated (collar on
   the top face) is y = -68.5 mm. Thread starts touch at y = -81.4 mm => 13.6 mm = 1.45 turns of travel, plus up to one
   turn before the single start catches (the phase at insertion is not controlled in v0).
 GOAL TEST of the env (FurnitureRLSimEnv._reward; config "assembled_pos_threshold" = [10, 5, 10] mm, ori_bound 0.94):
   relative position within 10 mm laterally and 5 mm along the axis, and -- for base-bulb only -- EVERY row of the
   relative rotation within cos >= 0.94 of Rz(pi). The second condition constrains the SPIN of the bulb about its own
   axis: phi (defined in _Lamp.bulb_rel; tightening decreases it) must be within +-19.9 deg of 0.
   Sweeping (phi, depth) over the two sampled thread surfaces: the bulb first seats at phi ~ 158 deg and the thread
   jams against its other flank at phi ~ 15 deg (+-8 deg from the 0.2 mm sampling), i.e. the base-bulb reward is only
   reachable in the last few degrees before the bulb is TIGHT. One turn earlier (phi = 0 again) the bulb is still
   7 mm high, outside the 5 mm window. This is assumption 1 below.
 Hood (47 g): truncated cone shell, 100 mm tall, wall 4.6 mm; top (narrow) end 51.4 mm above its origin, inner/outer
   radius 26.0/30.6 mm there, 39.4/44.0 mm at the bottom (slope 8 deg). Base-hood is position-only: hood origin 88.3 mm
   above the base origin (+-5 mm) and within 10 mm laterally. Dropping the sampled hood cone onto the sampled bulb
   profile, the hood comes to rest 17.6 mm above the bulb origin (nominal 20.5), i.e. on a seated bulb the hood ends
   2.2 mm below nominal: inside the window with 2.8 mm to spare, and it self-centres on the globe. Its bottom rim (inner
   r 40 mm) passes the corners of the base top plate (r 39 mm) with 1 mm clearance.
   Both rewards latch the first time the test holds, also while the part is still in the gripper.
 Gripper (URDF): k_ee_link has the orientation of panda_hand; the finger joints slide along hand +-y => fingers open
   along EE y (FINGER_AXIS = 1, also `finger_axis` kwarg). Pads: 17.5 mm wide (EE x), +-9.25 mm about the TCP along the
   approach axis, 15 mm thick; palm 37 mm above the TCP. Max opening 70 mm (globe 60, plate 55, hood rim 61-65).
   Joint 7 turns about the approach axis: for a gripper pointing down, heading(EE x) = const - q7. Checked with a
   forward-kinematics model built from the URDF (it reproduces the probed EE pose to 1 mm).
 Pin (FurnitureSimEnv._handle_bulb_rest_pose): while env_steps <= max_env_steps/2 (= 2500 with cap.runtime.make_env, so
   for the whole episode) the bulb is reset to its post-reset pose every physics step until |tcp - bulb_origin| <= 3 cm
   on each world axis; after that it is free for the rest of the episode. The globe centre is 35 mm from the origin
   along x, so grasping the globe directly would never release the pin -> explicit `bulb_unpin` waypoint.
 Fixture: front bar inner face at obstacle_x - 10 mm; side bars centred at obstacle_y +- 175 mm, inner faces at
   +-165 mm. Corner target for the base centre: (obstacle_x - 52.3 mm, obstacle_y + side * 122.7 mm).

======================================================================================================================
NOT VERIFIED (ranked by how likely it is to decide success; each with the experiment that settles it)
======================================================================================================================
 1. That a bulb tightened by this gripper reaches phi <= 20 deg before the thread jams (predicted jam 15 +- 8 deg; SDF
    contact margins could move it either way). Exp: run with --kw '{"stop_after": "screw"}' and read notes["screw_log"]
    (per stroke: step, height mm, phi deg, gripper turn deg, bulb turn deg) and notes["bulb_final"]; compare with reward_steps. If phi stalls above 20 deg
    with the bulb seated the torque is too low (raise screw_press / change screw_grasp_y) or the margin is real.
 2. What the globe grasp does to the bulb orientation: swings freely (gravity torque 0.016 Nm vs. pad friction of the
    same order) or is held. The upright servo covers both, but the gripper pitch at insertion differs.
    Exp: notes["free_swing"] (None: held, True: swung and hanging freely, False: swung but then came along with the
    gripper), notes["upright_tilt_deg"], notes["hold_pitch_deg"]; trace one env through bulb_lift / bulb_upright.
 3. Joint limits along the bulb path under the env's diff-IK (joint 6 for the forward-pitched gripper, joint 7 for the
    flip chosen by _Lamp.j7_pred, joints 2/4 = reach for the leaning grasp). In the kinematic stub (start joints
    randomised +-5 deg, parts +-1 cm / +-6 deg) the window is bulb_lean_deg 45..62: below it joint 6 saturates at the
    socket, above it the arm is stretched out at the grasp; at 57 the smallest margins are 0.65 rad (joint 2) and
    0.47 rad (joint 6). Once a joint saturates the diff-IK drifts into a configuration it does not recover from.
    Exp: trace joints in bulb_grasp .. bulb_insert; sweep bulb_lean_deg 50..60.
 4. That the released bulb stays standing in the socket (17 mm of plain stem in the bore, may lean up to ~12 deg) and
    that the top regrasp straightens it. Exp: final_stage counts for bulb_release / screw_approach, notes["insert"].
 5. Screw sense and stroke bookkeeping in contact: `screw_dir`=-1 from the mesh handedness; joint-7 wind-back logic
    only tested kinematically. Exp: notes["screw_log"]: height must fall ~9.4 mm per 360 deg of phi.
 6. That the base stays put while screwing (corner brace + TCP pinned on its axis; sim_config: table friction
    0.10, part friction 0.25, base 105 g, so friction alone holds nothing). Exp: notes["base_drift"] (mm, deg); try brace_push 0.002, corner_side -1, or "skip_base": true.
 7. Base grasp on the 6 mm lip of the top plate and the stall-detected pushes (`push_lead` sets the force).
    Exp: stop_after "base"; notes["brace"], notes["base_w"].
 8. Hood rim grasp: only 2-3 mm of clearance per finger on approach and the pads sit on an 8 deg cone (holds for
    mu >= 0.14; env mu = 0.25). Exp: compare hood_grasp "rim" vs "wall"; notes["hood_w"], notes["hood_final"].
 9. Rest height of the hood on the bulb (predicted 2.2 mm below nominal, window +-5 mm). Exp: notes["hood_final"].
10. Step budget: ~450 steps in the contact-free stub (base 50, bulb 95, screw 3 strokes 190-250, hood 110); expect
    more with real dynamics. Exp: stage_logs.
11. Bulb mass properties (hollow mesh; Isaac may compute the inertia differently) and whether the bulb rolls after the
    pin is released (the policy re-measures after 3 steps).
"""
import numpy as np

from cap.runtime import rot_z, axis_angle, from_axis_angle, rot_angle, down_rot, wrap

Z = np.array([0.0, 0.0, 1.0])

# column of ee_rot along which the fingers open (URDF: finger joints slide along hand y). Overridable: finger_axis kwarg.
FINGER_AXIS = 1
J7_LIM = 2.8973

# ---- geometry (metres; see the module docstring)
BASE_HALF = 0.04235  # half side of the square foot
BASE_TOP = 0.0458  # top face / socket mouth above the base origin
BULB_TIP = 0.053  # stem tip below the bulb origin
BULB_ASM = 0.0678  # assembled: bulb origin above the base origin
BULB_SEATED = 0.0685  # collar on the top face
THREAD_START = 0.0814  # bulb origin above the base origin when the thread starts touch
HOOD_ASM = 0.088324  # assembled: hood origin above the base origin
HOOD_ON_BULB = 0.0176  # hood origin above the bulb origin when the hood rests on the globe
HOOD_TOP = 0.0514  # top rim above the hood origin
HOOD_BOTTOM = 0.0486  # bottom rim below the hood origin
HOOD_WALL_R = 0.0283  # mid-wall radius at the top rim
FRONT_HALF_W = 0.010  # half width of the fixture bars
SIDE_DY = 0.175  # side bar centre line, from the front bar centre
POS_TOL = np.array([0.005, 0.005, 0.005])  # sim_config overrides "assembled_pos_threshold" to 5 mm on every axis
ORI_BOUND = 0.94

DEFAULTS = dict(
    # ---- general
    speed=0.02,  # free-space speed, m per step
    finger_axis=FINGER_AXIS,
    stop_after="",  # "base" | "bulb" | "screw": stop the plan after that part (for staged experiments)
    # ---- base
    skip_base=False,  # leave the base where it is (no brace)
    base_tries=2,
    base_grasp_depth=0.004,  # TCP below the top face of the base (the plate is 6.3 mm thick)
    base_w_min=0.040,  # closed width below this = missed the plate (plate: 0.055)
    base_lift=0.004,  # carried this high above the table
    corner_side=1,  # +1: left (+y) corner of the fixture, -1: right
    corner_gap=0.008,  # the carry ends this far from both walls, the rest is pushed
    push_extra=0.012,  # push at most corner_gap + this
    push_speed=0.004,
    push_lead=0.006,  # how far the command may run ahead of the EE while pushing (sets the contact force)
    # ---- bulb pick / insert
    bulb_tries=2,
    bulb_deadline=480,  # no new pick attempt after this step
    unpin_box=0.026,  # the first grasp target lies within this of the bulb origin on x and y (the env's pin box is 0.03)
    bulb_grasp_y=0.038,  # grasp centre along the bulb axis (globe centre)
    bulb_lean_deg=57.0,  # approach axis leans back from the normal of the bulb axis by this (see plan step 2)
    bulb_w_min=0.040,  # closed width below this = nothing in the hand (globe: 0.057-0.060)
    bulb_pre_dist=0.035,  # pre-grasp point this far back along the approach axis from the globe centre
    flip_min_deg=15.0,  # after unlean: a back-lean above this is flipped to a forward pitch
    unlean_ok_deg=20.0,  # a swung bulb is carried once the gripper is within this of vertical
    bulb_lift=0.15,
    upright_tol_deg=4.0,
    upright_iters=4,
    upright_rot_speed=0.12,
    swing_deg=30.0,  # after the lift: bulb axis further than this from vertical = the pads hold it (it did not swing down)
    carry_speed=0.015,  # speed while carrying the bulb
    align_heading=True,  # yaw the held bulb into the radial plane of the arm before pitching (see _Lamp.align_heading)
    align_max_deg=91.0,
    min_approach_elev_deg=54.0,  # the approach axis is never commanded flatter than this below the horizontal
    insert_clear=0.020,  # stem tip this high above the socket mouth before lowering
    insert_speed=0.004,
    insert_gain=0.6,  # lateral correction gain while lowering
    insert_timeout=70,
    insert_ok_margin=0.012,  # inserted if the bulb origin is within this of the thread-start height
    # ---- screw
    screw_dir=-1,  # sign of the EE yaw rate that tightens (-1: clockwise seen from above)
    screw_grasp_y=0.054,  # TCP along the bulb axis for the top grasp. The pads reach 9 mm below the TCP and must stay
    # ABOVE the equator of the globe (0.038): then closing wedges the bulb down into the socket. At the equator or
    # below, closing levers the bulb up and throws the whole lamp over (seen in v0).
    screw_clear=0.060,  # approach height above the grasp point
    screw_rate=0.15,  # rad per step while screwing
    wind_rate=0.22,  # rad per step while winding back (open gripper)
    rot_lead=0.35,  # the yaw command never runs further ahead of the measured yaw than this
    screw_press=0.004,  # TCP commanded this far below the measured grasp point while turning
    brace_push=0.0015,  # TCP biased this far towards the fixture corner while turning
    j7_margin=0.20,  # stay this far from the joint-7 limits
    max_strokes=6,
    stroke_timeout=60,
    wind_timeout=45,
    screw_deadline=800,  # go on to the hood at this step even if the bulb test has not passed
    done_margin=0.3,  # 0..1: fraction of the env tolerance kept in reserve by the policy's own goal test
    # ---- hood
    hood_tries=2,
    hood_grasp="rim",  # "rim": outside of the top rim, gripper centred on the hood | "wall": pinch the wall at the rim
    hood_rim_depth=0.006,  # TCP below the top rim (rim grasp)
    hood_wall_depth=0.010,  # TCP below the top rim (wall grasp)
    hood_clear=0.020,  # hood bottom this high above the bulb top while carried
    hood_lower_speed=0.004,
    hood_release_above=None,  # stop lowering this far above the nominal height (default: rim 0.0, wall 0.022)
    hood_lower_timeout=70,
)


# ------------------------------------------------------------------------------------------------------------- helpers
def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v * 0.0


def _heading(R):
    """heading (rad, about base z) of the gripper x axis."""
    return float(np.arctan2(R[1, 0], R[0, 0]))


def _grip_rot(z, f, finger_axis=FINGER_AXIS):
    """Gripper rotation with approach axis `z` and the fingers opening along `f` (made orthogonal to z)."""
    z = _unit(z)
    f = _unit(f - np.dot(f, z) * z)
    if finger_axis == 1:
        y = f
        x = np.cross(y, z)
    else:
        x = f
        y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


def _wrap4(a):
    """wrap to [-pi/4, pi/4): the yaw of a square."""
    return (a + np.pi / 4) % (np.pi / 2) - np.pi / 4


class _Stall:
    """until-callback for Robot.move_to: True once the EE has advanced less than `eps` per step along `d` for `n` steps."""

    def __init__(self, robot, d, n=4, eps=0.0003, skip=5, part=None):
        self.r, self.d, self.n, self.eps, self.skip, self.part = robot, _unit(d), n, eps, skip, part
        self.last = None
        self.count = 0
        self.steps = 0

    def __call__(self):
        s = float(np.dot(self.r.ee_pos() if self.part is None else self.r.part_pos(self.part), self.d))
        self.steps += 1
        if self.last is not None and self.steps > self.skip:
            self.count = self.count + 1 if s - self.last < self.eps else 0
        self.last = s
        return self.count >= self.n


# -------------------------------------------------------------------------------------------------------------- policy
class _Lamp:
    def __init__(self, robot, P):
        self.r = robot
        self.P = P
        self.fa = int(P["finger_axis"])
        self.brace = None  # (pos, rot) of the base when it was released at the fixture
        self.spin_prev = None
        self.spin_total = 0.0  # accumulated rotation of the bulb about its axis relative to the base (rad, signed)
        self.free_swing = None  # True: the grasped bulb hangs freely between the pads; False: held; None: not tested

    # ---------------------------------------------------------------------------------------------------- perception
    def base(self):
        p, R = self.r.part_pose("lamp_base")
        return p, R, -R[:, 1]

    def bulb(self):
        p, R = self.r.part_pose("lamp_bulb")
        return p, R, R[:, 1]

    def hood(self):
        p, R = self.r.part_pose("lamp_hood")
        return p, R, -R[:, 1]

    def socket(self):
        p, _, up = self.base()
        return p + up * BASE_TOP, up

    def bulb_rel(self):
        """Bulb relative to the base: (h, phi, lateral, tilt, rel_pos, rel_rot).
        h: bulb origin above the base origin along the base axis; phi: spin of the bulb about its axis such that the
        assembled pose Rz(pi) is phi = 0 (tightening a right-handed thread decreases phi); lateral: distance of the bulb
        origin from the base axis; tilt: angle between the bulb axis and the base axis."""
        pB, RB, _ = self.base()
        pb, Rb, _ = self.bulb()
        rp = RB.T @ (pb - pB)
        rR = RB.T @ Rb
        phi = float(np.arctan2(-rR[0, 2], -rR[0, 0]))
        tilt = float(np.arccos(np.clip(-rR[1, 1], -1, 1)))
        return -rp[1], phi, float(np.hypot(rp[0], rp[2])), tilt, rp, rR

    def bulb_done(self, margin=None):
        """The env's base-bulb goal test (task definition: lamp.py + config thresholds), with a safety margin."""
        m = self.P["done_margin"] if margin is None else margin
        _, _, _, _, rp, rR = self.bulb_rel()
        target_p = np.array([0.0, -BULB_ASM, 0.0])
        target_R = np.diag([-1.0, -1.0, 1.0])  # Rz(pi)
        if np.any(np.abs(rp - target_p) > POS_TOL * (1 - m)):
            return False
        cos = np.sum(rR * target_R, axis=1)
        return bool(np.all(cos >= ORI_BOUND + (1 - ORI_BOUND) * m))

    def hood_rel(self):
        pB, RB, _ = self.base()
        ph, _, _ = self.hood()
        return RB.T @ (ph - pB)

    def hood_done(self, margin=0.0):
        rp = self.hood_rel()
        return bool(np.all(np.abs(rp - np.array([0.0, -HOOD_ASM, 0.0])) <= POS_TOL * (1 - margin)))

    def bulb_in_socket(self):
        h, _, lat, tilt, _, _ = self.bulb_rel()
        return h < THREAD_START + 0.014 and lat < 0.02 and tilt < np.radians(25)

    def track_spin(self):
        phi = self.bulb_rel()[1]
        if self.spin_prev is not None:
            self.spin_total += wrap(phi - self.spin_prev)
        self.spin_prev = phi

    # ----------------------------------------------------------------------------------------------- gripper helpers
    def j7_pred(self, R):
        """Joint 7 after rotating the gripper to R by the shortest rotation (exact for a gripper pointing down, a good
        guide up to ~45 deg of tilt): the heading of the gripper x axis changes by minus the change of joint 7."""
        r = self.r
        return r.joint_positions()[6] - wrap(_heading(R) - _heading(r.ee_rot()))

    def yaw_for_j7(self, q7):
        """heading of a down-pointing gripper that puts joint 7 at q7 (reached without passing a joint-7 limit)."""
        r = self.r
        return _heading(r.ee_rot()) - (q7 - r.joint_positions()[6])

    def grip(self, z, f):
        """Gripper rotation with approach z and finger axis +-f; of the two, the one with joint 7 nearer to mid-range."""
        R = _grip_rot(z, f, self.fa)
        R2 = R @ rot_z(np.pi)
        return R if abs(self.j7_pred(R)) <= abs(self.j7_pred(R2)) else R2

    def ee_down_yaw(self):
        """a down-pointing gripper with the heading the gripper has now."""
        return down_rot(_heading(self.r.ee_rot()))

    def servo(self, err_fn, tol=0.002, iters=4, speed=0.012, timeout=14, rot=None):
        """Move the EE by the measured error of something it carries until the error is below tol."""
        r = self.r
        for _ in range(iters):
            e = np.asarray(err_fn(), dtype=np.float64)
            if np.linalg.norm(e) < tol:
                return True
            yield from r.move_to(r.ee_pos() + e, rot, speed=speed, tol=0.0015, timeout=timeout)
            yield from r.wait(1)
        return bool(np.linalg.norm(err_fn()) < 2 * tol)

    def push(self, direction, max_dist, part=None):
        """Push along `direction` until the motion (of `part`, else of the EE) stalls or max_dist. Returns the distance."""
        r, P = self.r, self.P
        d = _unit(direction)
        start = r.ee_pos()
        yield from r.move_to(start + d * max_dist, None, speed=P["push_speed"], lead=P["push_lead"], tol=0.001,
                             timeout=int(max_dist / P["push_speed"]) + 25, until=_Stall(r, d, part=part, n=3))
        r.set_target(r.ee_pos())  # stop pressing
        yield from r.wait(1)
        return float(np.dot(r.ee_pos() - start, d))

    def turn(self, sign, max_angle, pos_fn, rate, timeout, stop_fn=None):
        """Turn the down-pointing gripper about the vertical by up to max_angle (sign +1: yaw increasing) while holding
        the TCP at pos_fn(). Stops before the joint-7 limit, when stop_fn() is true, or when the rotation stalls.
        Returns the angle turned (rad, >= 0)."""
        r, P = self.r, self.P
        psi_start = _heading(r.ee_rot())
        psi_prev = psi_start
        turned, cmd, stuck = 0.0, 0.0, 0
        q7_prev = r.joint_positions()[6]
        # |q7| increasing, i.e. heading for a joint-7 limit; until measured, from "heading = const - q7" (gripper down)
        growing = (-sign) * np.sign(q7_prev) > 0
        for _ in range(int(timeout)):
            psi = _heading(r.ee_rot())
            d = wrap(psi - psi_prev) * sign
            turned += d
            psi_prev = psi
            q7 = r.joint_positions()[6]
            dq7 = (q7 - q7_prev) * np.sign(q7)
            if abs(dq7) > 1e-4:
                growing = dq7 > 0
            q7_prev = q7
            room = (J7_LIM - P["j7_margin"]) - abs(q7) if growing else np.inf  # joint-7 travel left
            if turned >= max_angle or room <= 0.5 * max(dq7, 0.0):
                break
            if stop_fn is not None and stop_fn():
                break
            stuck = stuck + 1 if (d < 0.01 and cmd - turned > 0.8 * P["rot_lead"]) else 0
            if stuck >= 6:
                break
            cmd = min(cmd + rate, turned + min(P["rot_lead"], max(room, 0.03)), max_angle + 0.05)
            r.set_target(pos_fn(), down_rot(psi_start + sign * cmd))
            yield
        r.set_target(r.cmd_pos, down_rot(_heading(r.ee_rot())))  # stop twisting
        return turned

    # ---------------------------------------------------------------------------------------------------------- base
    def stage_base(self):
        r, P = self.r, self.P
        grasped = False
        yaw = dyaw = 0.0
        for attempt in range(int(P["base_tries"])):
            r.stage("base_approach")
            p, R, up = self.base()
            psi_b = float(np.arctan2(R[1, 0], R[0, 0]))  # heading of the base x axis (a side of the square)
            dyaw = -_wrap4(psi_b)  # rotation that makes the base square to the fixture
            cands = [psi_b + k * np.pi / 2 for k in range(4)]

            def cost(y):
                q = self.j7_pred(down_rot(y))
                return max(abs(q), abs(q - dyaw))

            yaw = min(cands, key=cost)
            Rg = down_rot(yaw)
            g = p + up * BASE_TOP - Z * P["base_grasp_depth"]
            if r.gripper_width() < r.max_width - 0.006:
                yield from r.open_gripper()
            yield from r.move_to(g + Z * 0.05, Rg, speed=P["speed"], rot_speed=0.2, tol=0.004, timeout=70)
            yield from r.move_to(g, Rg, speed=0.012, tol=0.002, rot_tol=0.03, timeout=35)
            r.stage("base_grasp")
            w = yield from r.close_gripper()
            r.note("base_w", round(w, 4))
            if P["base_w_min"] < w < r.max_width - 0.003:
                grasped = True
                break
            yield from r.open_gripper()
            yield from r.move_rel([0, 0, 0.05], timeout=20)
        if not grasped:
            r.note("base_grasp_failed", True)
            self.brace = self.base()[:2]
            return False

        r.stage("base_carry")
        s = 1.0 if P["corner_side"] >= 0 else -1.0
        ob = r.obstacle_pos()
        wall_x = ob[0] - FRONT_HALF_W
        wall_y = ob[1] + s * (SIDE_DY - FRONT_HALF_W)
        gap = P["corner_gap"]
        tgt = np.array([wall_x - BASE_HALF - gap, wall_y - s * (BASE_HALF + gap)])
        Ra = down_rot(yaw + dyaw)
        yield from r.move_rel([0, 0, P["base_lift"]], speed=0.004, tol=0.0015, timeout=8)
        e0 = r.ee_pos()
        pb = self.base()[0]
        goal = np.array([e0[0] + tgt[0] - pb[0], e0[1] + tgt[1] - pb[1], e0[2]])
        yield from r.move_to(goal, Ra, speed=P["speed"], rot_speed=0.08, tol=0.003, rot_tol=0.03, timeout=90)

        def err():
            q = self.base()[0]
            return np.array([tgt[0] - q[0], tgt[1] - q[1], 0.0])

        yield from self.servo(err, tol=0.003, iters=2, rot=Ra)
        yield from r.move_rel([0, 0, -P["base_lift"]], speed=0.004, tol=0.0015, timeout=8)

        r.stage("base_brace")
        dx = yield from self.push([1, 0, 0], gap + P["push_extra"], part="lamp_base")
        dy = yield from self.push([0, s, 0], gap + P["push_extra"], part="lamp_base")
        yield from r.open_gripper()
        yield from r.wait(2)
        p, R, up = self.base()
        self.brace = (p, R)
        r.note("brace", dict(pos=np.round(p, 4).tolist(), yaw_err_deg=round(float(np.degrees(_wrap4(np.arctan2(R[1, 0], R[0, 0])))), 1),
                             push=[round(dx, 4), round(dy, 4)], up_z=round(float(up[2]), 3), t=r.t))
        yield from r.move_rel([0, 0, 0.08], speed=P["speed"], timeout=15)
        return True

    # ---------------------------------------------------------------------------------------------------------- bulb
    def bulb_grasp_rot(self, a, like=None):
        """Gripper rotation for grasping the lying bulb (axis a): fingers horizontal across the bulb, approach axis in the
        vertical plane of the bulb axis, leaning back from the downward normal of the axis by bulb_lean_deg."""
        g = np.radians(self.P["bulb_lean_deg"])
        ah = np.array([a[0], a[1], 0.0])
        if np.linalg.norm(ah) < 0.3:  # bulb (nearly) upright: any horizontal finger axis; use the radial direction
            ah = np.array([self.bulb()[0][0], self.bulb()[0][1], 0.0])
        f = _unit(np.cross(Z, ah))
        n = _unit(-Z + np.dot(Z, a) * a)  # normal of the bulb axis pointing down
        z = np.cos(g) * n - np.sin(g) * a
        if like is None:
            return self.grip(z, f)
        R = _grip_rot(z, f, self.fa)
        R2 = R @ rot_z(np.pi)
        return R if rot_angle(R, like) <= rot_angle(R2, like) else R2

    def clamp_elev(self, R_now, R_goal):
        """Shorten the rotation R_now -> R_goal so that the approach axis stays min_approach_elev below the horizontal."""
        lim = np.sin(np.radians(self.P["min_approach_elev_deg"]))
        w = axis_angle(R_goal @ R_now.T)
        if -R_goal[2, 2] >= lim:
            return R_goal
        lo, hi = 0.0, 1.0
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            if -(from_axis_angle(w * mid) @ R_now)[2, 2] >= lim:
                lo = mid
            else:
                hi = mid
        return from_axis_angle(w * lo) @ R_now

    def bulb_tilt(self):
        a = self.bulb()[2]
        w = np.cross(a, Z)
        return float(np.arctan2(np.linalg.norm(w), a[2])), w

    def upright(self, iters):
        """Rotate the gripper about the TCP until the measured bulb axis points up (stem down)."""
        r, P = self.r, self.P
        pos = r.cmd_pos.copy()
        tol = np.radians(P["upright_tol_deg"])
        for _ in range(int(iters)):
            ang, w = self.bulb_tilt()
            if ang < tol:
                return True
            s = np.linalg.norm(w)
            axis = w / s if s > 1e-6 else r.ee_rot()[:, self.fa]
            R_now = r.ee_rot()
            R_goal = self.clamp_elev(R_now, from_axis_angle(axis * ang) @ R_now)
            if rot_angle(R_now, R_goal) < 0.02:  # at the pitch limit (or nothing to do)
                break
            yield from r.move_to(pos, R_goal, rot_speed=P["upright_rot_speed"], tol=0.004, rot_tol=0.03,
                                 timeout=int(ang / P["upright_rot_speed"]) + 14)
            yield from r.wait(2)
        return self.bulb_tilt()[0] < 2.5 * tol

    def align_heading(self, xy=None):
        """Yaw the gripper (and what it holds) about the vertical through the TCP so that the pitch plane of the bulb
        contains the robot's base axis: the bulb axis (bulb lying in the hand) or the approach axis (bulb upright) then
        points radially outward at `xy`, and pitching the gripper needs joints 2/4/6 only instead of twisting 5 and 7."""
        r, P = self.r, self.P
        if not P["align_heading"]:
            return
        xy = r.ee_pos()[:2] if xy is None else np.asarray(xy)[:2]
        a = self.bulb()[2]
        v = a[:2] if np.linalg.norm(a[:2]) > 0.5 else r.ee_rot()[:2, 2]
        if np.linalg.norm(v) < 0.2:
            return
        d = wrap(np.arctan2(xy[1], xy[0]) - np.arctan2(v[1], v[0]))
        if abs(d) > np.pi / 2:  # pointing inward: align with the inward radial direction instead
            d = wrap(d + np.pi)
        if abs(d) < 0.05 or abs(d) > np.radians(P["align_max_deg"]):
            return
        yield from r.move_to(r.cmd_pos.copy(), rot_z(d) @ r.ee_rot(), rot_speed=0.1, tol=0.004, rot_tol=0.03,
                             timeout=int(abs(d) / 0.1) + 10)

    def unlean(self):
        """The bulb hangs upright by itself while the gripper still leans (far back: out of reach at the fixture).
        Turn the gripper to vertical in one go: the pads carry the bulb along only up to the tilt where gravity makes it
        slip (seen: ~20 deg), so after servoing the bulb upright again the gripper leans by that much less. Repeat."""
        r, P = self.r, self.P
        pos = r.cmd_pos.copy()
        log = []
        for _ in range(4):
            R = r.ee_rot()
            ang = float(np.arccos(np.clip(-R[2, 2], -1, 1)))  # approach axis from straight down
            log.append(round(float(np.degrees(ang)), 0))
            if ang < np.radians(P["unlean_ok_deg"]):
                break
            axis = _unit(np.cross(R[:, 2], -Z))
            yield from r.move_to(pos, from_axis_angle(axis * ang) @ R, rot_speed=P["upright_rot_speed"], tol=0.004,
                                 rot_tol=0.03, timeout=int(ang / P["upright_rot_speed"]) + 10)
            yield from r.wait(3)
            yield from self.upright(2)
            R2 = r.ee_rot()
            if ang - float(np.arccos(np.clip(-R2[2, 2], -1, 1))) < np.radians(4):
                break
        r.note("unlean_deg", log)
        self.free_swing = True
        return True

    def flip_lean(self):
        """A gripper that still leans back towards the robot with the bulb hanging upright: turn hand and bulb half a turn
        about the vertical through the TCP, so that it is pitched forward instead (reachable at the fixture)."""
        r, P = self.r, self.P
        R = r.ee_rot()
        ang = float(np.arccos(np.clip(-R[2, 2], -1, 1)))
        back = float(np.dot(R[:2, 2], _unit(r.ee_pos()[:2]))) < 0
        if not back or ang < np.radians(P["flip_min_deg"]) or self.bulb_tilt()[0] > np.radians(20):
            return
        q7 = r.joint_positions()[6]
        sgn = 1.0 if q7 > 0 else -1.0  # yaw increasing lowers joint 7
        if abs(q7 - sgn * np.pi) > J7_LIM - 0.3:
            r.note("flip_skipped", round(float(q7), 2))
            return
        pos = r.cmd_pos.copy()
        for _ in range(2):
            yield from r.move_to(pos, rot_z(sgn * np.pi / 2) @ r.cmd_rot, rot_speed=0.12, tol=0.004, rot_tol=0.04, timeout=25)
        yield from r.wait(2)
        yield from self.upright(2)
        r.note("flipped", r.t)

    def stage_bulb(self):
        r, P = self.r, self.P
        for attempt in range(int(P["bulb_tries"])):
            if attempt > 0 and r.t > P["bulb_deadline"]:
                break
            if self.bulb_in_socket():
                return True
            ok = yield from self.bulb_attempt()
            r.note("bulb_attempts", attempt + 1)
            if ok:
                return True
        return self.bulb_in_socket()

    def bulb_attempt(self):
        r, P = self.r, self.P
        # ---- release the env's pin: the TCP must come within 3 cm of the bulb origin
        r.stage("bulb_unpin")
        p, _, a = self.bulb()
        radial = _unit([p[0], p[1], 0.0])
        if np.dot(a, radial) < -0.2:
            r.note("bulb_reversed", True)  # globe towards the robot: the hold pose will point back at the robot
        Rg = self.bulb_grasp_rot(a)
        if r.gripper_width() < r.max_width - 0.006:
            yield from r.open_gripper()
        up_first = r.ee_pos()
        if up_first[2] < 0.10:
            yield from r.move_to([up_first[0], up_first[1], 0.12], None, speed=P["speed"], timeout=15)
        # The bulb stays pinned (and so perfectly still) until the TCP is within 3 cm of its origin on every axis; once
        # released it rocks on the table by centimetres within a second (seen in the traces), so a separate "unpin"
        # waypoint followed by a slow approach finds it somewhere else. Instead: come down the approach axis onto a
        # point of the bulb axis that is just inside the pin box (the bulb is released only when the open fingers are
        # already around the globe, which cages it), slide the last millimetres to the globe centre, close at once.
        zee = Rg[:, 2]
        s_u = min(P["bulb_grasp_y"], P["unpin_box"] / max(abs(a[0]), abs(a[1]), 1e-6))
        c_u = p + a * s_u
        pre = c_u - zee * P["bulb_pre_dist"]
        yield from r.move_to(pre + Z * 0.06, Rg, speed=P["speed"], rot_speed=0.2, tol=0.004, rot_tol=0.04, timeout=70)
        yield from r.move_to(pre, Rg, speed=0.015, tol=0.002, rot_tol=0.02, timeout=25)
        r.stage("bulb_grasp")
        yield from r.move_to(c_u, Rg, speed=0.010, tol=0.002, rot_tol=0.03, timeout=25)
        for _ in range(8):  # now free: follow the measured globe centre
            p, _, a = self.bulb()
            c = p + a * P["bulb_grasp_y"]
            if np.linalg.norm(c - r.ee_pos()) < 0.002:
                break
            r.step_toward(c, Rg, speed=0.008)
            yield
        w = yield from r.close_gripper()
        r.note("bulb_w", round(w, 4))
        if not (P["bulb_w_min"] < w < r.max_width - 0.002):
            r.note("bulb_grasp_miss", r.t)
            yield from r.open_gripper()
            yield from r.move_rel(-zee * 0.06, speed=0.015, timeout=15)
            return False

        r.stage("bulb_lift")
        z0 = self.bulb()[0][2]
        yield from r.move_rel([0, 0, P["bulb_lift"]], speed=0.015, tol=0.004, timeout=45)
        if self.bulb()[0][2] - z0 < 0.5 * P["bulb_lift"] or r.gripper_width() < P["bulb_w_min"]:
            r.note("bulb_lift_lost", r.t)
            yield from r.open_gripper()
            return False

        def tip_err(clear):
            m, upB = self.socket()
            pb, _, ab = self.bulb()
            return m + upB * clear - (pb - ab * BULB_TIP)

        r.stage("bulb_upright")
        m, upB = self.socket()
        want_tip = m + upB * P["insert_clear"]
        tilt, w = self.bulb_tilt()
        held = tilt > np.radians(P["swing_deg"])
        if held:
            # The pads hold the bulb (it is still lying in the hand). Yaw it into the radial plane of the arm at the
            # socket, then pitch it upright WHILE moving out to the socket: at the pick position the gripper leans back
            # (hand beyond the bulb: near the reach limit further out), at the socket it is pitched forward (joint 6
            # near its upper limit further in), so the rotation and the translation have to go together.
            yield from self.align_heading(want_tip)
            tilt, w = self.bulb_tilt()
            R_now, tcp = r.ee_rot(), r.ee_pos()
            Rrot = from_axis_angle(_unit(w) * tilt)
            R_goal = self.clamp_elev(R_now, Rrot @ R_now)
            Rrot = R_goal @ R_now.T
            pb, _, ab = self.bulb()
            tip_after = tcp + Rrot @ (pb - ab * BULB_TIP - tcp)  # where the tip goes if the bulb turns with the gripper
            goal = tcp + want_tip - tip_after
            yield from r.move_to(goal, R_goal, speed=P["carry_speed"], rot_speed=P["upright_rot_speed"], tol=0.004,
                                 rot_tol=0.03, timeout=int(max(np.linalg.norm(goal - tcp) / P["carry_speed"],
                                                               tilt / P["upright_rot_speed"])) + 25)
            yield from r.wait(2)
        yield from self.upright(P["upright_iters"])
        # A gripper that leans back towards the robot (the bulb swung upright by itself) or is pitched far forward is
        # brought to vertical, which is possible only if the bulb hangs freely between the pads (tested in unlean).
        R = r.ee_rot()
        ang = float(np.arccos(np.clip(-R[2, 2], -1, 1)))
        if not held and ang > np.radians(P["unlean_ok_deg"]):
            yield from self.unlean()
            yield from self.flip_lean()
        r.note("free_swing", self.free_swing)
        r.note("upright_tilt_deg", round(float(np.degrees(self.bulb_tilt()[0])), 1))
        r.note("hold_pitch_deg", round(float(np.degrees(np.arccos(np.clip(-r.ee_rot()[2, 2], -1, 1)))), 1))

        # ---- stem tip over the socket mouth
        r.stage("bulb_over_socket")
        e = tip_err(P["insert_clear"])
        if np.linalg.norm(e) > 0.004:
            yield from r.move_to(r.ee_pos() + e, None, speed=P["carry_speed"], tol=0.003,
                                 timeout=int(np.linalg.norm(e) / P["carry_speed"]) + 25)
            yield from r.wait(1)
        yield from self.upright(1)
        yield from self.servo(lambda: tip_err(P["insert_clear"]), tol=0.0015, iters=4, speed=0.008, timeout=10)

        # ---- lower until the thread starts touch
        r.stage("bulb_insert")
        stall, last_h, h = 0, None, None
        for k in range(int(P["insert_timeout"])):
            m, upB = self.socket()
            pb, _, ab = self.bulb()
            h = float(np.dot(pb - self.base()[0], upB))
            if h <= THREAD_START + 0.001:
                break
            e = m - (pb - ab * BULB_TIP)
            lat = e - np.dot(e, upB) * upB
            n = np.linalg.norm(lat)
            lat = lat * P["insert_gain"] * min(1.0, 0.004 / max(n * P["insert_gain"], 1e-9))
            dz = P["insert_speed"] if n < 0.003 else 0.0  # do not push down while off the axis
            r.set_target(r.ee_pos() + lat - Z * dz, r.cmd_rot)
            yield
            if last_h is not None and k > 8:
                stall = stall + 1 if last_h - h < 0.0003 else 0
            last_h = h
            if stall >= 8:
                break
        r.set_target(r.ee_pos(), r.cmd_rot)
        h, phi, lat, tilt, _, _ = self.bulb_rel()
        r.note("insert", dict(h=round(h, 4), phi_deg=round(float(np.degrees(phi)), 1), lat=round(lat, 4),
                              tilt_deg=round(float(np.degrees(tilt)), 1), t=r.t))

        r.stage("bulb_release")
        zee = r.ee_rot()[:, 2]
        yield from r.open_gripper()
        yield from r.wait(2)
        yield from r.move_rel(-zee * 0.06, speed=0.015, tol=0.004, timeout=15)
        yield from r.wait(2)
        ok = self.bulb_in_socket() and self.bulb_rel()[0] < THREAD_START + P["insert_ok_margin"]
        if not ok:
            r.note("bulb_not_standing", r.t)
        return ok

    # --------------------------------------------------------------------------------------------------------- screw
    def stage_screw(self):
        r, P = self.r, self.P
        sgn = 1.0 if P["screw_dir"] > 0 else -1.0
        gy = P["screw_grasp_y"]
        s = 1.0 if P["corner_side"] >= 0 else -1.0
        bias = np.array([P["brace_push"], s * P["brace_push"], 0.0])

        def grasp_point():
            pb, _, ab = self.bulb()
            return pb + ab * gy

        def press_target():
            # xy: the axis of the base WHERE IT WAS BRACED (following the measured base would let it wander off)
            g = grasp_point()
            pB = self.brace[0] if self.brace is not None else self.base()[0]
            return np.array([pB[0], pB[1], g[2] - P["screw_press"]]) + bias

        def stop():
            self.track_spin()
            return self.bulb_done()

        r.stage("screw_approach")
        if r.gripper_width() < r.max_width - 0.006:
            yield from r.open_gripper()
        e = r.ee_pos()
        g = grasp_point()
        zc = g[2] + P["screw_clear"]
        if e[2] < zc - 0.01:
            yield from r.move_to([e[0], e[1], zc], None, speed=P["speed"], tol=0.006, timeout=15)
        yield from r.move_to(g + Z * P["screw_clear"], self.ee_down_yaw(), speed=P["speed"], rot_speed=0.2, tol=0.004,
                             rot_tol=0.04, timeout=60)
        hold = r.cmd_pos.copy()
        yield from self.turn(-sgn, 2 * np.pi, lambda: hold, P["wind_rate"], P["wind_timeout"])
        g = grasp_point()
        yield from r.move_to(g, None, speed=0.012, tol=0.002, timeout=30)

        log = []
        noprog = 0
        self.spin_prev = None
        self.spin_total = 0.0
        self.track_spin()
        for k in range(int(P["max_strokes"])):
            if self.bulb_done():
                break
            if r.t > P["screw_deadline"]:
                r.note("screw_deadline_hit", r.t)
                break
            r.stage("screw_grasp")
            g = grasp_point()
            if np.linalg.norm(r.ee_pos() - g) > 0.0015:
                yield from r.move_to(g, None, speed=0.008, tol=0.001, timeout=12)
            w = yield from r.close_gripper(timeout=10)
            if w < P["bulb_w_min"]:
                r.note("screw_grasp_miss", r.t)
                yield from r.open_gripper()
                yield from r.move_rel([0, 0, 0.04], speed=0.015, timeout=8)
                yield from r.move_to(grasp_point() + Z * 0.04, None, speed=0.015, tol=0.003, timeout=20)
                noprog += 1
                if noprog >= 3 or not self.bulb_in_socket():
                    break
                continue

            r.stage("screw_turn")
            spin0 = self.spin_total
            turned = yield from self.turn(sgn, 2 * np.pi, press_target, P["screw_rate"], P["stroke_timeout"], stop_fn=stop)
            self.track_spin()
            dspin = self.spin_total - spin0
            h, phi, lat, tilt, _, _ = self.bulb_rel()
            log.append([r.t, round(h * 1000, 1), round(float(np.degrees(phi)), 1), round(float(np.degrees(turned)), 0),
                        round(float(np.degrees(dspin)), 0)])
            r.note("screw_log", log)  # per stroke: step, bulb height mm, phi deg, gripper turn deg, bulb turn deg

            r.stage("screw_release")
            done = self.bulb_done()
            yield from r.open_gripper(timeout=8)
            if done:
                break
            noprog = noprog + 1 if abs(dspin) < 0.15 else 0
            if noprog >= 2:
                r.note("screw_no_progress", r.t)
                break
            r.stage("screw_windback")
            hold = r.ee_pos()
            yield from self.turn(-sgn, 2 * np.pi, lambda: hold, P["wind_rate"], P["wind_timeout"])

        r.stage("screw_release")
        if r.gripper_width() < r.max_width - 0.006:
            yield from r.open_gripper(timeout=8)
        h, phi, lat, tilt, _, _ = self.bulb_rel()
        r.note("bulb_final", dict(h=round(h, 4), phi_deg=round(float(np.degrees(phi)), 1), lat=round(lat, 4),
                                  tilt_deg=round(float(np.degrees(tilt)), 1), goal=self.bulb_done(0.0), t=r.t,
                                  spin_total_deg=round(float(np.degrees(self.spin_total)), 0)))
        if self.brace is not None:
            pB, RB, _ = self.base()
            r.note("base_drift", [round(float(np.linalg.norm(pB - self.brace[0])) * 1000, 1),
                                  round(float(np.degrees(rot_angle(self.brace[1], RB))), 1)])
        yield from r.move_rel([0, 0, 0.07], speed=P["speed"], tol=0.005, timeout=12)
        return self.bulb_done(0.0)

    # ---------------------------------------------------------------------------------------------------------- hood
    def stage_hood(self):
        r, P = self.r, self.P
        wall = P["hood_grasp"] == "wall"
        rel_above = P["hood_release_above"]
        if rel_above is None:
            rel_above = 0.022 if wall else 0.0
        for attempt in range(int(P["hood_tries"])):
            r.stage("hood_approach")
            if r.gripper_width() < r.max_width - 0.006:
                yield from r.open_gripper()
            p, _, up = self.hood()
            if up[2] < 0.9:
                r.note("hood_not_upright", round(float(up[2]), 2))
            top = p + up * HOOD_TOP
            Rg = down_rot(self.yaw_for_j7(0.0))
            if wall:
                f = Rg[:, self.fa]
                tcp = top + f * HOOD_WALL_R - Z * P["hood_wall_depth"]
            else:
                tcp = top - Z * P["hood_rim_depth"]
            e = r.ee_pos()
            zc = max(e[2], tcp[2] + 0.06)
            if e[2] < zc - 0.01:
                yield from r.move_to([e[0], e[1], zc], None, speed=P["speed"], tol=0.006, timeout=15)
            yield from r.move_to([tcp[0], tcp[1], zc], Rg, speed=P["speed"], rot_speed=0.2, tol=0.003, rot_tol=0.03, timeout=80)
            yield from r.move_to(tcp + Z * 0.02, Rg, speed=0.015, tol=0.002, rot_tol=0.03, timeout=25)
            yield from r.move_to(tcp, Rg, speed=0.006, lead=0.008, tol=0.002, timeout=25, until=_Stall(r, -Z, n=4))
            r.set_target(r.ee_pos(), Rg)
            r.stage("hood_grasp")
            w = yield from r.close_gripper()
            r.note("hood_w", round(w, 4))
            held = (0.002 < w < 0.014) if wall else (0.045 < w < r.max_width - 0.001)
            z0 = self.hood()[0][2]
            if held:
                yield from r.move_rel([0, 0, 0.03], speed=0.008, tol=0.003, timeout=12)
                held = self.hood()[0][2] - z0 > 0.015
            if not held:
                r.note("hood_grasp_miss", r.t)
                yield from r.open_gripper()
                yield from r.move_rel([0, 0, 0.05], speed=0.015, timeout=10)
                continue

            # ---- lift clear of the bulb, go over the lamp axis
            r.stage("hood_lift")
            pB, _, upB = self.base()
            pb, _, ab = self.bulb()
            on_lamp = self.bulb_in_socket()
            axis_top = pb + ab * 0.068 if on_lamp else pB + upB * BASE_TOP
            z_carry = axis_top[2] + HOOD_BOTTOM + P["hood_clear"]  # height of the hood origin while carried
            ph = self.hood()[0]
            yield from r.move_rel([0, 0, max(z_carry - ph[2], 0.0)], speed=P["speed"], tol=0.004, timeout=30)

            def axis_xy():
                pB2, _, upB2 = self.base()
                if self.bulb_in_socket():
                    pb2, _, ab2 = self.bulb()
                    return pb2 + ab2 * 0.038  # globe centre: what the hood has to slide over
                return pB2 + upB2 * (BULB_ASM + 0.038)

            def xy_err():
                q = self.hood()[0]
                t = axis_xy()
                return np.array([t[0] - q[0], t[1] - q[1], 0.0])

            r.stage("hood_over_bulb")
            e = xy_err()
            yield from r.move_to(r.ee_pos() + e, None, speed=P["speed"], tol=0.003, timeout=int(np.linalg.norm(e) / P["speed"]) + 25)
            yield from r.wait(2)
            yield from self.servo(xy_err, tol=0.002, iters=3, speed=0.008, timeout=10)

            # ---- lower until the hood sits on the globe (stops descending) or reaches the release height
            r.stage("hood_lower")
            stall, last = 0, None
            for k in range(int(P["hood_lower_timeout"])):
                pB, _, upB = self.base()
                hh = float(np.dot(self.hood()[0] - pB, upB))  # hood origin above the base origin
                target_h = (self.bulb_rel()[0] + HOOD_ON_BULB) if self.bulb_in_socket() else HOOD_ASM
                if hh <= target_h + rel_above + 0.0005:
                    break
                e = xy_err()
                n = np.linalg.norm(e)
                e = e * 0.5 * min(1.0, 0.003 / max(0.5 * n, 1e-9))
                r.set_target(r.ee_pos() + e - Z * min(P["hood_lower_speed"], hh - target_h - rel_above + 0.001), r.cmd_rot)
                yield
                if last is not None and k > 8:
                    stall = stall + 1 if last - hh < 0.0003 else 0
                last = hh
                if stall >= 6:
                    break
            r.set_target(r.ee_pos(), r.cmd_rot)

            r.stage("hood_release")
            yield from r.open_gripper()
            yield from r.wait(4)
            yield from r.move_rel([0, 0, 0.08], speed=0.015, tol=0.005, timeout=15)
            rp = self.hood_rel()
            r.note("hood_final", dict(lateral=round(float(np.hypot(rp[0], rp[2])), 4), h=round(float(-rp[1]), 4),
                                      nominal_h=HOOD_ASM, goal=self.hood_done(), t=r.t))
            if self.hood_done() or -rp[1] > 0.06:  # on the lamp (even if not within tolerance): do not pull it off again
                return self.hood_done()
        return self.hood_done()


def policy(robot, **kw):
    """Generator policy for one environment (see the module docstring). Keyword arguments: DEFAULTS."""
    unknown = sorted(set(kw) - set(DEFAULTS))
    if unknown:
        raise ValueError("lamp_v0: unknown policy arguments %s (known: %s)" % (unknown, sorted(DEFAULTS)))
    P = dict(DEFAULTS)
    P.update(kw)
    L = _Lamp(robot, P)

    if P["skip_base"]:
        L.brace = L.base()[:2]
    else:
        yield from L.stage_base()
    if P["stop_after"] == "base":
        robot.stage("stopped_after_base")
        return

    standing = yield from L.stage_bulb()
    robot.note("bulb_standing", bool(standing))
    if P["stop_after"] == "bulb":
        robot.stage("stopped_after_bulb")
        return

    if standing:
        yield from L.stage_screw()
    else:
        robot.stage("bulb_failed")
        if robot.gripper_width() < robot.max_width - 0.006:
            yield from robot.open_gripper()
        e = robot.ee_pos()
        yield from robot.move_to([e[0], e[1], max(e[2], 0.20)], None, speed=P["speed"], timeout=15)
    if P["stop_after"] == "screw":
        robot.stage("stopped_after_screw")
        return

    # the hood goes on even if the bulb test did not pass (the pairs are rewarded independently)
    yield from L.stage_hood()
    robot.stage("done")
