"""Code-as-Policies controller for FurnitureBench `round_table` (FurnitureRLSimEnv, state observations). Version 1.

V1 = v0 debugged in the simulator on development scenes; see "Changes from v0" at the end of this docstring. The text below
it is the v0 analysis (written before any simulator run) and is kept for reference; where the simulator disagreed the
"Changes" section wins.


NOT YET RUN IN THE SIMULATOR. Everything below was derived on CPU from the meshes, the URDFs, the env source and the probe
file `cap/notes/probe_round_table.txt`, and exercised only against a kinematic stand-in (Franka FK + lagged pseudo-inverse
IK with joint limits; parts that attach to the gripper by rule and an ideal-helix thread model). In that stand-in the whole
plan runs to both "assembled" tests in ~350 steps for randomised scenes and recovers from injected drops, which checks the
bookkeeping, the frames and the reach, and nothing else. Contact, friction and real thread behaviour are untested: see
"Unverified assumptions" at the end.

Plan (stage names are the `robot.stage(...)` labels)
----------------------------------------------------
The top stays where it lies (boss up); the leg is stood up and screwed into the top's boss; the base is put on the leg and
screwed into the leg's hole. Final stack: top (z up) - leg (local +y up, stud down) - base (local +z up, stud down).

  settle        open gripper, wait a few steps for the reset impulse to die out
  top_brace     (optional, off by default: brace_top=1 front bar, 2 = front bar + left side bar) grasp the boss, drag the top
                against the fixture, release
  leg_pick      the leg lies on its round collar, axis horizontal, hole end away from the robot. Grasp the collar near
                the hole end (leg y = 0.038) with the fingers closing horizontally across the leg and the gripper leaning
                `leg_tilt_deg` = 45 deg from vertical in the vertical plane of the leg axis, hand over the hole end,
                approach axis pointing down and back towards the robot. Lift, check that the leg came along, retry otherwise.
  leg_upright   make the leg axis the top's axis (stud down). With a 45 deg lean this is exactly half a turn of the gripper
                about its own approach axis (= joint 7 alone): afterwards the gripper again leans 45 deg towards the robot
                and the leg hangs vertically from the fingers. The finger assignment at the pick is chosen so that joint 7
                has room for that half turn. Then closed loop on the measured leg pose: stud tip onto the hole axis, leg
                axis parallel to the top axis.
                (Why not lean the other way: with the hand on the robot side the gripper would have to point 45-55 deg
                outward at x ~ 0.5, z ~ 0.1, which needs joint 6 beyond its 3.75 rad limit - the kinematic stand-in ran into
                that limit - whereas leaning towards the robot has > 1.3 rad of joint-6 room. Why the collar and not the
                square section: with the hand leaning over the hole end the palm would cut into the collar.)
  leg_insert    lower the stud into the boss, servoing the lateral error, until the thread start is reached or motion stalls
  leg_release   open, back out along the gripper's own approach axis, check that the leg stands in the hole
  leg_regrasp   top-down grasp on the round collar, after winding joint 7 to the end of its range
  leg_screw     strokes: turn (screw_dir) while pushing down gently and following the leg, until joint 7 runs out; open,
                wind back, close, repeat. Stops when the measured top-leg relative pose passes the assembly test (same test
                as the task definition, computed from the observed part poses) plus a little extra tightening.
  base_pick     top-down grasp across the hub of the cross-shaped base along a diagonal between the arms (the fingers lock
                against the arm flanks, so torque is transmitted by shape). Grasp yaw chosen among the 4 equivalent ones for
                the longest first screw stroke. Lift, check, retry.
  base_align    servo the base stud tip onto the leg axis above the leg, base axis parallel to leg axis
  base_insert   lower until the thread start / stall
  base_screw    same stroke loop without releasing first; regrasp = open, lift above the arms, turn back 3 quarter turns,
                lower onto the diagonal again, close
  done          open, retreat upwards

Step budget (10 Hz; assumes ~0.02 m/step and ~0.2 rad/step are reachable): leg pick+upright+insert+regrasp ~90,
leg screw ~90-150 (1.6-2.6 turns, 5 rad strokes, 2 regrasps), base pick+align+insert ~45, base screw ~125 (3 strokes of
up to 270 deg) => ~350-400 steps in the kinematic stand-in; expect more in the sim. Each retry of a pick costs ~50.

Geometry (all derived from the .obj meshes with plain python: bounding boxes, radial profiles along the axis, planar
slices, and a helix fit of the thread vertices)
-----------------------------------------------------------------------------------------------------------------------
top   (round_table_top.obj; axis = local z, pose origin on the axis 1.2 mm above the underside)
      tray: disc r = 0.100, floor at z = 0.005, rim r 0.094-0.100 up to z = 0.0175
      boss: tube outer r = 0.0213 from z = 0.005 to 0.0312, bore r = 0.0125 with ONE internal thread ridge
      (crest r = 0.011) between z = 0.006 and 0.026.
leg   (round_table_leg.obj; axis = local y)
      y -0.0394 .. -0.012  male stud, crest r 0.0122, root r 0.0078; first 4.5 mm is a plain r = 0.010 pilot
      y -0.012  ..  0.013  square section 31 x 31 mm (flats normal to local x and z)
      y  0.013  ..  0.0519 round collar r = 0.0213 with a bore r = 0.0125 (thread ridge crest 0.011) from y = 0.022 up
      In the probe the leg lies with +y (hole end) pointing along base +x and the stud towards the robot.
base  (round_table_base.obj; axis = local z. NOTE: the bounding box is x,y +-0.065, z -0.0288..0.0112, not y-thin)
      z -0.0288 .. -0.0017 male stud (same thread), first 6 mm plain pilot r = 0.010
      z -0.0017 ..  0.0113 a "+" of four arms along local +-x, +-y: hub ~31 mm wide, necks 21-25 mm wide, pads to r = 0.065.
      Across a diagonal (45 deg between arms) the material is ~40 mm wide (upstream FSM: base_grip_width = 0.04).
      At reset it stands on its stud tip (pose z = 0.029 = stud length): it may tip over when the reset impulse hits it.
thread: single start, right-handed, lead 9.4-9.6 mm per turn (helix fit coherence 0.85-0.95). Right-handed => turning the
      upper (male) part clockwise seen from above (negative yaw rate about base +z) screws it down: screw_dir = -1.
      The upstream scripted FSM also turns negative about z.
assembled relative poses (furniture/round_table.py) and tolerances (config assembled_pos_threshold = [10, 5, 10] mm per
      axis of the FIRST part's frame, every row of the relative rotation with cosine >= 0.94 => about +-20 deg about the
      screw axis):
        leg in top frame : p = (0, 0, 0.044375), R = Rz(pi + pi/36) Rx(pi/2)   (axial tolerance 10 mm)
        base in leg frame: p = (0, 0.053125, 0), R = Ry(pi/2) Rx(-pi/2)        (axial tolerance  5 mm)
      Transforming the male thread into the female part's frame with these poses and comparing helix phases: at the
      nominal relative yaw the male part sits ~2 mm (leg) / ~3 mm (base) above the nominal height on the thread helix,
      and the shoulders touch at about -1 mm (leg) / +0.5 mm (base). So each reward should fire roughly a quarter turn
      before the joint is tight, inside the axial tolerance, and exactly once (the previous turn is ~9.5 mm higher).
      Free insertion before the threads meet: ~11 mm for both joints (remaining depth then ~16 mm = ~1.6 turns, plus up
      to one turn until the thread start catches).
gripper (franka_panda.urdf): TCP (k_ee_link) = hand + 0.1034 along the approach axis, fingers slide along hand y
      (FINGER_AXIS = 1), pads span TCP +-9 mm along the approach axis and 17.5 mm across. An FK model built from the
      standard Franka DH parameters + this URDF reproduces the probe's initial EE pose and rotation from the probe's
      joint angles (to 1 mm / 0.001), so the frame conventions are consistent. Joint 7 turns the gripper about its own
      approach axis, so for a downward gripper ee yaw = bearing + const - q7 (q7_yaw_sign = -1). That sign is only used
      to plan where joint 7 ends up after a move; it is re-measured during the first move, and all q7-limited loops look
      at |q7| only. Observation from the stand-in: the pseudo-inverse IK does not turn the wrist with joint 7 alone, it
      also swings joints 1/3/5 by up to ~0.7 rad during a 5 rad stroke (elbow moves sideways); harmless kinematically.
kinematics checked in the stand-in (nominal scene +-1.2 cm, +-9 deg): smallest distance to a joint limit over the whole
      episode (28 scenes) q1 0.9, q2 0.75, q3 1.3, q4 0.42, q5 1.6, q6 0.84, q7 0.35 rad.

Unverified assumptions, ranked by how likely they are to break the first run (with the sim experiment that settles each)
-----------------------------------------------------------------------------------------------------------------------
 1. The simulated SDF threads behave like the ideal helix: they catch within one turn under a ~2 mm commanded push,
    do not cross-thread, and the male part descends ~9.5 mm per turn.
    Experiment: run 8 envs with --trace; plot notes["leg_screw"] / trace: remaining depth vs. cumulative relative yaw.
    Sweep screw_push (0.001..0.005) and screw_rot_speed (0.1..0.25).
 2. The assembly test passes before the joint bottoms out (thread phase estimate above is +-1 mm; base tolerance is 5 mm).
    Experiment: look at notes["leg_screw"]["rem_at_ok"], ["yaw_err_at_ok"] and, for failures, ["end"] == "jam"/"slip"
    with rem and yaw_err. If the joint is tight but yaw is outside +-20 deg, nothing in the controller can fix it.
 3. The top (122 g, table friction ~0.1) does not co-rotate with the leg while screwing, and top+leg do not co-rotate with
    the base. A round top cannot be braced against rotation by the fixture; the controller only pushes down harder
    (screw_push_max) when it sees the mate turning with the part.
    Experiment: notes[...]["mate_turn"] (rad the mate turned during the screw). If large: raise screw_push, try brace_top=2.
 4. The base still stands upright on its 20 mm wide stud tip after the reset impulse (if it tips over it rests ~23 deg
    tilted; the grasp is computed in the base frame so a tilted approach is attempted, but it is untested and the fingers
    may hit the table).
    Experiment: print the base tilt at t = 5 for 128 envs; check stage "base_pick" failures.
 5. The leaning leg grasp holds: flat pads on the round collar are two line contacts, so the leg can pivot about the
    finger axis while it is rolled upright and when the stud touches the boss (the servo corrects the measured pose, but a
    large pivot may not be recoverable). Also unverified: palm / finger bodies clear the table and the leg at 45 deg (pad
    corner ~9 mm above the table from the URDF finger boxes; palm corner ~25 mm assuming a 64 mm thick palm).
    Experiment: notes["leg_grasp_width"] (~0.043), and the leg pose in the EE frame during "leg_upright" from a trace.
    Knobs: leg_tilt_deg (35..55), leg_grasp_y (0.030..0.040), leg_grasp_dz.
 6. Kinematics of the real controller: joint 7 really does the half turn (the plan assumes roll about the approach axis ==
    joint 7, true for the URDF), and the env's diff-IK (PD lag, null-space drift, no limit avoidance) stays as far from the
    limits as the stand-in did. The leg lies with its hole end away from the robot in every low-randomness reset
    (otherwise the lean direction flips and is not checked).
    Experiment: trace joints for stages leg_pick..leg_insert; notes["leg_upright_plan"] vs. the q7 actually reached.
 7. After release the leg stands in the boss (pilot ~11 mm deep) upright enough (a few degrees) for the top-down regrasp.
    Experiment: notes["leg_rem_released"], notes["leg_tilt_released"].
 8. Finger friction is enough to turn the round collar (leg screw relies on friction; the base grasp is shape-locked).
    Experiment: notes["leg_screw"]["slip_steps"]; if high, lower screw_rot_speed or grasp lower (leg_screw_grasp_y).
 9. Tracking speed: I assumed the joint PD (1000/200) gives a ~0.2 s lag, so ~0.02 m and ~0.2 rad per step are reachable
    with the lead limits used here. If it is slower the step budget grows proportionally (screwing dominates).
    Experiment: steps per stage from stage_logs.
10. FINGER_AXIS = 1 (fingers open along ee_rot[:, 1]); from the URDF + FK check, not from a grasp in the sim.
    Experiment: first leg grasp: width ~0.043 means correct; ~0.065 (cannot close, leg is 91 mm long) means flip it.
11. Thread handedness (screw_dir = -1). If the part turns reverse_after_turns turns without getting deeper the
    controller flips the direction once by itself and notes "screw_dir_flipped_to".
12. If both pairs first pass the test in the same control step the env gives a single reward (rewards = any(...)), which
    the runner would count as failure. Cannot happen with this plan (the base is far away while the leg is screwed).
Not handled at all in v0: leg standing stud-up, base lying stud-up, anything knocked off the table; recovery picks of a
leg lying in an arbitrary direction are attempted with the same lean rule but their reach is unchecked.

Changes from v0 (simulator, development scenes only; evidence in cap/scratch/out/rt_v1_*.json)
-----------------------------------------------------------------------------------------------------------------------
Result: v0 7/32 (seed 1) -> v1 127/128 (seed 1) and 128/128 (seed 2) at 1000 steps; last reward at step ~440 (median),
~520 (max).
What the simulator showed and what was changed:
 a. Success tolerance is 5 mm on every axis (POS_THR), and the stop test now mirrors the env's (scale 0.95, cos 0.945).
 b. Threads: after release the leg rests 9.0 mm above the assembled depth (not 16). On the helix the assembled yaw is
    first met ~5-6 mm above the assembled depth (leg ~4.7-5.6, base ~6), i.e. at or outside the tolerance, and the next
    time only at the bottom, where the part keeps turning freely. So both joints are now turned to the bottom and then on
    until the yaw window: the leg is seated (leg_seat_rem) before the base is fetched, the base needs >= ~4.7 rad from
    insertion and reaches the window when (insertion yaw - turned) = -2 pi.
 c. base_insert_yaw = -0.9: the held base is yawed to this relative yaw on the way to the leg, so the window comes after
    5.5 rad of relative turn (2 strokes, 1 regrasp) instead of 6.6 (v0: yaw ~ +0.2 by accident), and never 0.1 rad too
    early (two envs at -1.7 missed the window and needed another full turn).
 d. Seating the leg first also stops most of the co-rotation: with an unseated leg the base dragged the leg round by ~4 rad
    (ee turn 9-18 rad for 6.6 rad of relative turn); with a seated leg ~2.5 rad (ee turn 8).
 e. base_pick took 125 steps because of a move to an exactly vertical gripper built with ee_frame(-Z, .): the hand ran
    into a yaw limit cycle (+0.3 rad per step away from the goal whenever the final target was commanded) until the
    timeout. Not understood; the move was unnecessary and is removed. down_rot()-style targets do not show it.
 f. Base regrasp failed in 24/32: (1) 22 mm of lift was not enough, the open fingers still dragged the base backwards
    (unscrewing it) during the rewind -> 40 mm; (2) the free base keeps creeping round on the thread under its own weight
    and the pads fit between the arms only within ~5 deg (grasp width is 0.054, not 0.040) -> hover and descent now
    track the measured base pose every step, a blocked descent / bad width is retried.
 g. The tilt servo in the screw loop (hand follows the part axis) fed back on itself (hand 30 deg off vertical, joint 6
    towards its stop) -> removed; the hand is kept vertical, only the lateral offset is servoed.
 h. screw_push 2 -> 5 mm; slip (mate co-rotating) no longer ends a screw (max_slip_steps 400); leg regrasp retried.
Remaining failures seen: 1/256 (leg came out to 9.8 mm at the end of the leg screw, then the base regrasp failed 3x).
In the 32-env run before (b-d, g): base knocked over (tilt 0.57 rad) once, base grasp width 0.033 once, leg regrasp
closing on nothing twice; none of these recurred in 288 later episodes but they are not specifically fixed.

All uncertain numbers are in DEFAULTS and can be overridden: python -m cap.run round_table round_table_v1 --kw '{"screw_push": 0.003}'
"""
import numpy as np

from cap.runtime import rot_x, rot_y, rot_z, axis_angle, from_axis_angle, rot_angle, wrap

# column of ee_rot along which the fingers open (URDF: panda_finger_joint axis = hand y). Flip to 0 if a sim grasp says so.
FINGER_AXIS = 1

TOP, LEG, BASE = "round_table_top", "round_table_leg", "round_table_base"
Z = np.array([0.0, 0.0, 1.0])

# --- geometry from the meshes (part-local frames, metres)
TOP_BOSS_TOP = 0.0312          # top: height of the boss rim above the pose origin (axis = local z)
TOP_RADIUS = 0.100
LEG_STUD_TIP = -0.0394         # leg: axis = local y; stud tip
LEG_END = 0.0519               # leg: hole end
BASE_STUD_TIP = -0.0288        # base: axis = local z; stud tip
# --- assembled relative poses and tolerances (task definition)
NOM_LEG_P = np.array([0.0, 0.0, 0.044375])
NOM_LEG_R = rot_z(np.pi + np.pi / 36) @ rot_x(np.pi / 2)
NOM_BASE_P = np.array([0.0, 0.053125, 0.0])
NOM_BASE_R = rot_y(np.pi / 2) @ rot_x(-np.pi / 2)
POS_THR = np.array([0.005, 0.005, 0.005])   # sim_config.py overrides the config value: 5 mm on every axis
COS_THR = 0.94

DEFAULTS = dict(
    # ---- signs / limits
    screw_dir=-1.0,            # yaw rate sign (about base +z) that tightens; -1 = clockwise from above (right-hand thread)
    q7_yaw_sign=-1.0,          # d(ee yaw)/d(q7) for a downward gripper (= -d(roll about the approach axis)/d(q7)); only
                               # used to plan where joint 7 ends up after a move; re-measured online in the first rewind
    q7_limit=2.897,
    q7_margin=0.30,            # stay this far (rad) from the joint-7 limits
    lead_per_turn=0.0095,      # thread lead (m per turn), from the mesh helix fit
    # ---- generic motion (per 0.1 s control step)
    speed=0.03, rot_speed=0.15, lead=0.04, rot_lead=0.4,
    fine_speed=0.01,
    settle_steps=5,
    retries=3,
    # ---- top
    brace_top=0,               # 0 leave the top where it is, 1 push it against the front bar, 2 into the front-left corner
    top_grasp_dz=0.022,        # TCP height above the top origin when holding the boss
    brace_speed=0.012,
    # ---- leg pick (lying leg)
    leg_tilt_deg=45.0,         # gripper lean from vertical at the pick; it leans (90 - this) when the leg is upright
    leg_grasp_y=0.038,         # grasp point along the leg axis: on the round collar near the hole end (0 = square section)
    leg_grasp_dz=0.0,          # TCP height offset from the leg axis at the pick
    leg_pre_dist=0.06,         # pre-grasp distance back along the approach axis
    leg_lift=0.10,
    leg_grip_min=0.024, leg_grip_max=0.056,   # accepted finger gap after closing on the leg (collar 0.043, square 0.031)
    # ---- leg upright / insert
    insert_heading_deg=180.0,  # heading of the leaning gripper's approach axis relative to the radial direction robot base
                               # -> top. 180 = pointing back at the robot (joint 6 has room only on that side)
    insert_clear=0.012,        # stud tip height above the rim of the hole while aligning
    insert_step=0.006,         # commanded descent per step while inserting (also bounds the contact force)
    insert_rem=0.0175,         # stop inserting when the remaining depth to the assembled pose is below this
    insert_rem_ok=0.024,       # a stall above this remaining depth means the stud sits on the rim, not in the hole
    align_tol=0.0015, align_ang_tol=0.03, align_timeout=45, insert_timeout=45,
    release_retreat=0.07,
    # ---- leg screw (top-down grasp on the collar)
    leg_screw_grasp_y=0.032,
    leg_screw_grip_min=0.030, leg_screw_grip_max=0.056,
    leg_extra_turn=7.0,        # cap (rad) on the tightening after the assembly test first passes
    leg_seat_rem=0.0003,       # after the test passed keep turning the leg until it is this close to the assembled depth (seated)
    # ---- screw loop
    screw_rot_speed=0.20, screw_rot_lead=0.45,
    screw_slow_speed=0.08,     # rotation speed while the relative yaw is near the assembled yaw (so the test is sampled)
    screw_slow_window=0.6,     # rad
    rewind_rot_speed=0.25, rewind_rot_lead=0.6,
    screw_push=0.005,          # commanded depth (m) below the measured TCP height while turning: sets the axial force
    screw_push_max=0.008,
    screw_xy_gain=0.5, screw_tilt_gain=0.3,
    max_strokes=9, stroke_timeout=70,
    reverse_after_turns=1.6,   # flip screw_dir once if the part turned this many turns without getting deeper (0 = never)
    max_slip_steps=400,         # give up a screw after this many steps in which the gripper turns but the joint does not
    check_pos_scale=0.95, check_cos=0.945,      # own (slightly stricter) version of the assembly test used as stop criterion
    # ---- base
    base_grasp_dz=0.010,       # TCP height above the base origin (pads must stay above the arm underside at -0.0017)
    base_diag_deg=45.0,        # finger axis direction in the base x-y plane
    base_grip_min=0.028, base_grip_max=0.058,
    base_pre_dz=0.06,
    base_carry_clear=0.02,     # stud tip clearance above the leg end while carrying / aligning
    base_regrasp_lift=0.040, base_rewind_quarters=3,
    base_insert_yaw=-0.9,      # relative yaw (rad, base about the leg axis, 0 = assembled yaw) at which the base is put on the leg
    base_extra_turn=0.35,
    final_lift=0.06,
)


# ------------------------------------------------------------------------------------------------------------ small maths
def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _horiz(v):
    return _unit(np.array([v[0], v[1], 0.0]))


def ee_frame(approach, finger):
    """EE rotation with the approach axis (ee z) along `approach` and the finger-opening axis along `finger`."""
    z = _unit(np.asarray(approach, dtype=np.float64))
    f = np.asarray(finger, dtype=np.float64)
    f = _unit(f - np.dot(f, z) * z)
    if FINGER_AXIS == 1:
        y = f
        x = np.cross(y, z)
    else:
        x = f
        y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


def finger_dir(R):
    return R[:, FINGER_AXIS].copy()


def _heading(R):
    """heading of the ee x axis in the base x-y plane (used only to measure how far something turned about vertical)"""
    return float(np.arctan2(R[1, 0], R[0, 0]))


def _align(a, b):
    """smallest rotation taking unit vector a onto unit vector b"""
    w = np.cross(a, b)
    s = np.linalg.norm(w)
    c = float(np.dot(a, b))
    if s < 1e-9:
        if c > 0:
            return np.eye(3)
        p = _unit(np.cross(a, [1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.cross(a, [0.0, 1.0, 0.0]))
        return from_axis_angle(p * np.pi)
    return from_axis_angle(w / s * np.arctan2(s, c))


def _angle(a, b):
    return float(np.arctan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b)))


def _clamp_vec(v, m):
    n = np.linalg.norm(v)
    return v if n <= m else v / n * m


def is_assembled(rel_p, rel_R, nom_p, nom_R, pos_scale=1.0, cos_thr=COS_THR):
    """The task's assembly test (FurnitureRLSimEnv._reward) on a relative pose measured from the observed part poses."""
    pos_ok = bool(np.all(np.abs(rel_p - nom_p) <= POS_THR * pos_scale))
    rot_ok = bool(np.all(np.sum(rel_R * nom_R, axis=1) >= cos_thr))
    return pos_ok and rot_ok


class _Turn:
    """accumulates an angle without wrap-around"""

    def __init__(self, h0):
        self.h = h0
        self.cum = 0.0

    def update(self, h):
        self.cum += wrap(h - self.h)
        self.h = h
        return self.cum


# ------------------------------------------------------------------------------------------------ measured joint states
def leg_in_top(robot, P):
    """state of the top-leg screw joint. Axes point 'up' (opposite to the insertion direction)."""
    pt, Rt = robot.part_pose(TOP)
    pl, Rl = robot.part_pose(LEG)
    am, a = Rt[:, 2], Rl[:, 1]
    rel_p, rel_R = Rt.T @ (pl - pt), Rt.T @ Rl
    yaw = float(np.arctan2(rel_R[1, 0], rel_R[0, 0]))
    return dict(
        p=pl, a=a, pm=pt, am=am, tip=pl + a * LEG_STUD_TIP,
        rem=float(rel_p[2] - NOM_LEG_P[2]),
        lat=(pt + am * np.dot(pl - pt, am)) - pl,
        yaw=yaw, yaw_err=float(wrap(yaw - (np.pi + np.pi / 36))),
        mate_heading=float(np.arctan2(Rt[1, 0], Rt[0, 0])),
        ok=is_assembled(rel_p, rel_R, NOM_LEG_P, NOM_LEG_R, P["check_pos_scale"], P["check_cos"]),
    )


def base_in_leg(robot, P):
    """state of the leg-base screw joint."""
    pl, Rl = robot.part_pose(LEG)
    pb, Rb = robot.part_pose(BASE)
    am, a = Rl[:, 1], Rb[:, 2]
    rel_p, rel_R = Rl.T @ (pb - pl), Rl.T @ Rb
    # rotation of the base about the leg's +y: nominal base x axis is (0, 0, -1) in the leg frame
    yaw = float(np.arctan2(-rel_R[0, 0], -rel_R[2, 0]))
    return dict(
        p=pb, a=a, pm=pl, am=am, tip=pb + a * BASE_STUD_TIP,
        rem=float(rel_p[1] - NOM_BASE_P[1]),
        lat=(pl + am * np.dot(pb - pl, am)) - pb,
        yaw=yaw, yaw_err=float(wrap(yaw)),
        mate_heading=float(np.arctan2(Rl[1, 0], Rl[0, 0])),
        ok=is_assembled(rel_p, rel_R, NOM_BASE_P, NOM_BASE_R, P["check_pos_scale"], P["check_cos"]),
    )


# ------------------------------------------------------------------------------------------------------ motion helpers
def _move(robot, P, pos, rot=None, speed=None, rot_speed=None, tol=0.004, rot_tol=0.05, timeout=80, until=None):
    return (yield from robot.move_to(pos, rot, speed=P["speed"] if speed is None else speed,
                                     rot_speed=P["rot_speed"] if rot_speed is None else rot_speed, tol=tol, rot_tol=rot_tol,
                                     timeout=timeout, lead=P["lead"], rot_lead=P["rot_lead"], until=until))


def _q7_pred(robot, P, pos, roll):
    """joint 7 after moving the TCP to `pos` and rolling the gripper by `roll` rad about its own approach axis
    (roll about the approach axis IS joint 7; moving sideways around the base adds the change of bearing)."""
    pe = robot.ee_pos()
    dbear = np.arctan2(pos[1], pos[0]) - np.arctan2(pe[1], pe[0])
    return robot.joint_positions()[6] - P["q7_yaw_sign"] * (roll + dbear)


def _roll_to(robot, rot):
    """roll (rad, about the current approach axis, in (-pi, pi]) contained in the rotation from the current EE to `rot`"""
    Lr = robot.ee_rot().T @ rot
    return float(np.arctan2(Lr[1, 0], Lr[0, 0]))


def _plan_roll(robot, P, pos, rot):
    """the roll (shortest, or a full turn the other way) that keeps joint 7 inside its range. -> (roll, predicted q7)"""
    r0 = _roll_to(robot, rot)
    lim = P["q7_limit"] - P["q7_margin"]
    cands = sorted((r0, r0 - 2 * np.pi, r0 + 2 * np.pi), key=abs)
    for r in cands:
        if abs(_q7_pred(robot, P, pos, r)) <= lim:
            return r, _q7_pred(robot, P, pos, r)
    r = min(cands, key=lambda c: abs(_q7_pred(robot, P, pos, c)))
    return r, _q7_pred(robot, P, pos, r)


def _fly(robot, P, pos, rot, roll=None, speed=None, rot_speed=None, tol=0.004, rot_tol=0.05, timeout=90):
    """Like move_to, but the roll about the gripper's own approach axis (= joint 7) is an explicit signed angle that may
    exceed pi, so that joint 7 goes where it was planned to go instead of the shortest way round (which may end at a
    joint limit: the env's diff-IK does not avoid limits). roll=None: choose it with _plan_roll."""
    speed = P["speed"] if speed is None else speed
    rot_speed = P["rewind_rot_speed"] if rot_speed is None else rot_speed
    pos = np.asarray(pos, dtype=np.float64)
    if roll is None:
        roll, _ = _plan_roll(robot, P, pos, rot)
    p0, R0 = robot.ee_pos(), robot.ee_rot()
    q7_0 = robot.joint_positions()[6]
    expect = roll + np.arctan2(pos[1], pos[0]) - np.arctan2(p0[1], p0[0])   # joint 7 should move by -q7_yaw_sign * this
    w = axis_angle(rot_z(-roll) @ R0.T @ rot)       # what is left after taking out the roll (in the EE frame)
    n = max(1.0, np.ceil(max(np.linalg.norm(pos - p0) / speed, abs(roll) / rot_speed, np.linalg.norm(w) / rot_speed)))
    s = 0.0
    for _ in range(int(timeout)):
        p, R = robot.ee_pos(), robot.ee_rot()
        if s >= 1.0 and np.linalg.norm(pos - p) < tol and rot_angle(R, rot) < rot_tol:
            dq = robot.joint_positions()[6] - q7_0
            if abs(expect) > 0.5 and abs(dq) > 0.25 and np.linalg.norm(w) < 1.0:   # check the sign convention on the way
                sgn = -float(np.sign(dq * expect))
                if sgn != P["q7_yaw_sign"]:
                    robot.note("q7_yaw_sign_flipped_to", sgn)
                P["q7_yaw_sign"] = sgn
            return True
        if s < 1.0:
            pc, Rc = p0 + s * (pos - p0), R0 @ rot_z(s * roll) @ from_axis_angle(s * w)
            if np.linalg.norm(pc - p) < P["lead"] and rot_angle(R, Rc) < P["rewind_rot_lead"]:
                s = min(1.0, s + 1.0 / n)
        robot.set_target(p0 + s * (pos - p0), R0 @ rot_z(s * roll) @ from_axis_angle(s * w))
        yield
    return False


def _held_goal(robot, c, a, c_goal, a_goal):
    """EE pose that would bring the held part's point c / axis a to c_goal / a_goal (part assumed rigid in the hand)."""
    pe, Re = robot.ee_pos(), robot.ee_rot()
    Ral = _align(a, a_goal)
    return c_goal + Ral @ (pe - c), Ral @ Re


def _servo_held(robot, P, measure, speed, tol, ang_tol, timeout, min_width=0.012):
    """Closed loop: every step re-measure the held part and move the EE by the part's pose error.
    measure() -> (c, a, c_goal, a_goal). Returns True when the point is within tol and the axis within ang_tol.
    Stops (False) when the fingers have closed below min_width, i.e. the part is no longer in the hand: chasing the
    pose error of a part that does not move with the hand would drive the arm away."""
    for _ in range(int(timeout)):
        if robot.gripper_width() < min_width:
            return False
        c, a, cg, ag = measure()
        if np.linalg.norm(cg - c) < tol and _angle(a, ag) < ang_tol:
            return True
        pg, Rg = _held_goal(robot, c, a, cg, ag)
        yield from robot.move_to(pg, Rg, speed=speed, rot_speed=P["rot_speed"], tol=0.0, rot_tol=0.0, timeout=1,
                                 lead=P["lead"], rot_lead=P["rot_lead"])
    return False


def _insert(robot, P, state, tip_goal_height, timeout, min_width=0.012):
    """Lower the held male part along the mate axis, servoing the stud tip onto the axis.
    state() -> joint state dict; tip_goal_height(st) -> wanted tip height above the mate origin along the mate axis.
    Returns ("depth" | "stall" | "lost" | "timeout", last state)."""
    hist = []
    st = state()
    for k in range(int(timeout)):
        st = state()
        if robot.gripper_width() < min_width:
            return "lost", st
        if st["rem"] <= P["insert_rem"]:
            return "depth", st
        hist.append(st["rem"])
        if len(hist) > 6 and hist[-7] - hist[-1] < 0.0006:
            return "stall", st
        h = float(np.dot(st["tip"] - st["pm"], st["am"]))
        h_goal = max(h - P["insert_step"], tip_goal_height)
        c_goal = st["pm"] + st["am"] * h_goal
        pg, Rg = _held_goal(robot, st["tip"], st["a"], c_goal, st["am"])
        yield from robot.move_to(pg, Rg, speed=P["insert_step"], rot_speed=0.05, tol=0.0, rot_tol=0.0, timeout=1,
                                 lead=P["insert_step"] + 0.002, rot_lead=0.2)
    return "timeout", st


def _q7_at_limit(robot, P, q_prev):
    """True when joint 7 is inside the margin of a limit and still moving towards it (independent of sign conventions)."""
    q = robot.joint_positions()[6]
    # 1.5 steps of look-ahead at the current joint speed: the arm lags the command and keeps moving for a moment
    return abs(q) + 1.5 * abs(q - q_prev) >= P["q7_limit"] - P["q7_margin"] and abs(q) > abs(q_prev) + 0.003


def _rewind(robot, P, pos, axis, angle_cap, speed=None):
    """Gripper open: turn about `axis` against the screw direction until joint 7 reaches the far end of its range or
    `angle_cap` (rad) has been turned. Returns the angle actually turned (measured, >= 0)."""
    d = -float(np.sign(P["screw_dir"]))
    speed = P["rewind_rot_speed"] if speed is None else speed
    R0 = robot.ee_rot()
    robot.set_target(pos, R0)
    trk = _Turn(_heading(R0))
    cmd = 0.0
    q_prev = robot.joint_positions()[6]
    q_start = q_prev
    for _ in range(int(angle_cap / speed) + 25):
        meas = trk.update(_heading(robot.ee_rot()))
        if abs(meas) >= angle_cap - 0.03:
            break
        if _q7_at_limit(robot, P, q_prev):
            break
        q_prev = robot.joint_positions()[6]
        cmd = d * min(abs(cmd) + speed, abs(meas) + P["rewind_rot_lead"], angle_cap)
        robot.set_target(pos, from_axis_angle(axis * cmd) @ R0)
        yield
    # stop where we are (the command may be ahead of the measured pose)
    robot.set_target(pos, robot.ee_rot())
    yield
    turned = trk.update(_heading(robot.ee_rot()))
    dq = robot.joint_positions()[6] - q_start
    if abs(turned) > 0.5 and abs(dq) > 0.3:  # measure the sign relation yaw <-> q7 for later planning
        P["q7_yaw_sign"] = float(np.sign(dq * turned))
        robot.note("q7_yaw_sign_meas", P["q7_yaw_sign"])
    return abs(turned)


def _screw(robot, P, name, state, regrasp, extra_turn, may_reverse=True, seat_rem=None):
    """Stroke loop. The gripper must already hold the male part. state() -> joint state dict; regrasp() is a generator that
    opens, winds joint 7 back and closes again (returns False if it could not re-grip).
    Returns True if the assembly test passed.
    If the part has been turned `reverse_after_turns` turns without getting deeper, the screw direction is flipped once
    (for both joints: P["screw_dir"] is changed)."""
    d = float(np.sign(P["screw_dir"]))
    info = dict(strokes=0, turned=0.0, ee_turned=0.0, slip_steps=0, jams=0, mate_turn=0.0, end="", t0=robot.t,
                push=P["screw_push"], dir=d)
    robot.note(name if may_reverse else name + "_reversed", info)
    st = state()
    part_trk = _Turn(st["yaw"])
    mate_trk = _Turn(st["mate_heading"])
    info["rem_start"] = st["rem"]
    push = P["screw_push"]
    ok_at = None      # part turn (rad, in the tightening direction) when the test first passed
    jams_in_a_row = 0
    W = 8
    for stroke in range(int(P["max_strokes"])):
        info["strokes"] = stroke + 1
        # vertical gripper at the measured heading (same construction as runtime.down_rot). The hand is NOT made to follow
        # the part's tilt: in the simulator that fed back on itself (hand tilts -> leg tilts -> hand tilts more, joint 6
        # ran to its stop)
        R_ref = rot_z(_heading(robot.ee_rot())) @ rot_x(np.pi)
        xy_ref = robot.ee_pos()
        ee_trk = _Turn(_heading(R_ref))
        cmd = 0.0
        q_prev = robot.joint_positions()[6]
        hist = []
        why = "timeout"
        for k in range(int(P["stroke_timeout"])):
            st = state()
            ee_cum = ee_trk.update(_heading(robot.ee_rot()))
            part_cum = part_trk.update(st["yaw"])
            info["mate_turn"] = mate_trk.update(st["mate_heading"])
            info["turned"], info["rem"], info["yaw_err"] = d * part_cum, st["rem"], st["yaw_err"]
            if st["ok"] and ok_at is None:
                ok_at = d * part_cum
                info["ok_t"], info["rem_at_ok"], info["yaw_err_at_ok"] = robot.t, st["rem"], st["yaw_err"]
            if ok_at is not None and (d * part_cum - ok_at >= extra_turn or (seat_rem is not None and st["rem"] <= seat_rem)):
                why = "done"
                break
            if _q7_at_limit(robot, P, q_prev):
                why = "q7"
                break
            q_prev = robot.joint_positions()[6]
            if robot.gripper_width() < 0.012:
                why = "lost"
                break
            if (may_reverse and ok_at is None and P["reverse_after_turns"] > 0
                    and d * part_cum > P["reverse_after_turns"] * 2 * np.pi and info["rem_start"] - st["rem"] < 0.0015):
                why = "reverse"
                break
            if info["slip_steps"] >= int(P["max_slip_steps"]):
                why = "slip"
                break
            hist.append((d * ee_cum, d * part_cum))
            if len(hist) > W:
                d_ee, d_part = hist[-1][0] - hist[-1 - W][0], hist[-1][1] - hist[-1 - W][1]
                if d_ee < 0.12:  # the gripper itself no longer turns although commanded: tight or wedged
                    why = "jam"
                    break
                if d_ee > 0.5 and d_part < 0.3 * d_ee:  # gripper turns, the joint does not: finger slip or mate co-rotating
                    info["slip_steps"] += 1
                    if ok_at is not None:
                        why = "done"
                        break
                    if info["slip_steps"] % W == 0:
                        push = min(push + 0.001, P["screw_push_max"])
                        info["push"] = push
            # --- command
            near = ok_at is None and abs(st["yaw_err"]) < P["screw_slow_window"] and st["rem"] < 0.012
            sp = P["screw_slow_speed"] if near else P["screw_rot_speed"]
            cmd = d * min(abs(cmd) + sp, abs(ee_cum) + P["screw_rot_lead"])
            # keep the part's axis on / parallel to the mate's axis, follow the part down and push a little
            xy_ref = xy_ref + _clamp_vec(st["lat"] * P["screw_xy_gain"], 0.003) * np.array([1.0, 1.0, 0.0])
            pe = robot.ee_pos()
            pos = np.array([xy_ref[0], xy_ref[1], pe[2] - push - P["lead_per_turn"] * sp / (2 * np.pi)])
            robot.set_target(pos, rot_z(cmd) @ R_ref)
            yield
        info["ee_turned"] += abs(ee_trk.cum)
        info["end"] = why
        # stop pushing / turning before anything else
        robot.set_target(robot.ee_pos(), robot.ee_rot())
        if why in ("done", "slip"):
            break
        if why == "reverse":
            P["screw_dir"] = -P["screw_dir"]
            robot.note("screw_dir_flipped_to", P["screw_dir"])
            if not (yield from regrasp()):
                info["end"] = "regrasp_failed"
                break
            return (yield from _screw(robot, P, name, state, regrasp, extra_turn, may_reverse=False, seat_rem=seat_rem))
        if why == "jam":
            info["jams"] += 1
            jams_in_a_row += 1
            if ok_at is not None or jams_in_a_row >= 2:
                break
        else:
            jams_in_a_row = 0
        if stroke + 1 >= int(P["max_strokes"]):
            break
        if not (yield from regrasp()):
            info["end"] = "regrasp_failed"
            break
    info["t1"] = robot.t
    info["ok"] = ok_at is not None
    return ok_at is not None


# ---------------------------------------------------------------------------------------------------------------- stages
def _brace_top(robot, P):
    """optional: drag the top against the fixture (front bar, and the left side bar for brace_top == 2)."""
    robot.stage("top_brace")
    pt, Rt = robot.part_pose(TOP)
    ob = robot.obstacle_pos()
    R = ee_frame(-Z, finger_dir(robot.ee_rot()) * np.array([1.0, 1.0, 0.0]))
    g = pt + Z * P["top_grasp_dz"]
    yield from _move(robot, P, g + Z * 0.06, R)
    yield from _move(robot, P, g, R, speed=0.015)
    yield from robot.close_gripper()
    goal = np.array([ob[0] - 0.010 - TOP_RADIUS + 0.004, pt[1], g[2]])  # +4 mm: press into the bar a little
    if int(P["brace_top"]) >= 2:
        goal[1] = ob[1] + 0.175 - 0.010 - TOP_RADIUS + 0.004
    last = [robot.part_pos(TOP), 0]

    def stuck():  # the top stopped following although the gripper is still commanded forward
        p = robot.part_pos(TOP)
        last[1] = last[1] + 1 if np.linalg.norm(p - last[0]) < 0.0005 else 0
        last[0] = p
        return last[1] >= 6

    yield from robot.move_to(goal, R, speed=P["brace_speed"], lead=0.012, timeout=90, until=stuck)
    robot.set_target(robot.ee_pos(), robot.ee_rot())
    yield from robot.open_gripper()
    yield from _move(robot, P, robot.ee_pos() + Z * 0.07, R)


def _pick_leg_lying(robot, P):
    """grasp the lying leg with a tilted gripper and lift it. Returns True if the leg is in the hand."""
    pl, Rl = robot.part_pose(LEG)
    u = Rl[:, 1]
    uh = _horiz(u)
    tau = np.deg2rad(P["leg_tilt_deg"])
    approach = -np.cos(tau) * Z - np.sin(tau) * uh   # leaning over the hole end, pointing down and back towards the stud
    f = np.cross(Z, uh)
    g = pl + u * P["leg_grasp_y"] + Z * P["leg_grasp_dz"]
    # the two finger assignments differ by half a turn of joint 7. Standing the leg up later is (for a 45 deg lean) another
    # half turn about the approach axis, so take the one that leaves joint 7 near +-pi/2
    plans = []
    for C in (ee_frame(approach, f), ee_frame(approach, -f)):
        roll, q7p = _plan_roll(robot, P, g, C)
        plans.append((abs(abs(q7p) - np.pi / 2), roll, C))
    plans.sort(key=lambda x: x[0])
    _, roll, R = plans[0]
    yield from robot.open_gripper()
    yield from _fly(robot, P, g - approach * P["leg_pre_dist"], R, roll)
    # refresh the grasp point (the leg may still have been rolling when the approach started)
    pl, Rl = robot.part_pose(LEG)
    g = pl + Rl[:, 1] * P["leg_grasp_y"] + Z * P["leg_grasp_dz"]
    yield from _move(robot, P, g, R, speed=0.015, tol=0.002)
    w = yield from robot.close_gripper()
    robot.note("leg_grasp_width", w)
    if not (P["leg_grip_min"] < w < P["leg_grip_max"]):
        return False
    z0 = robot.part_pos(LEG)[2]
    yield from _move(robot, P, robot.ee_pos() + Z * P["leg_lift"], R)
    return robot.part_pos(LEG)[2] - z0 > 0.5 * P["leg_lift"] and robot.gripper_width() > P["leg_grip_min"]


def _pick_leg_standing(robot, P):
    """the leg stands stud-down somewhere but not in the hole: top-down grasp on the collar, lift."""
    pl, Rl = robot.part_pose(LEG)
    a = Rl[:, 1]
    R = ee_frame(-a, finger_dir(robot.ee_rot()))
    g = pl + a * P["leg_screw_grasp_y"]
    yield from robot.open_gripper()
    yield from _move(robot, P, g + a * 0.06, R)
    yield from _move(robot, P, g, R, speed=0.015, tol=0.002)
    w = yield from robot.close_gripper()
    if not (P["leg_screw_grip_min"] < w < P["leg_screw_grip_max"]):
        return False
    z0 = robot.part_pos(LEG)[2]
    yield from _move(robot, P, robot.ee_pos() + Z * 0.07, R)
    return robot.part_pos(LEG)[2] - z0 > 0.03


def _leg_standing_in_hole(robot, P):
    st = leg_in_top(robot, P)
    return np.linalg.norm(st["lat"]) < 0.008 and float(np.dot(st["a"], st["am"])) > 0.9 and st["rem"] < 0.030


def _leg_to_hole(robot, P):
    """leg in the hand (any grasp): make it upright over the hole, insert, release. Returns True if it stands in the hole."""
    robot.stage("leg_upright")
    pt, Rt = robot.part_pose(TOP)
    pl, Rl = robot.part_pose(LEG)
    pe, Re = robot.ee_pos(), robot.ee_rot()
    at = Rt[:, 2]
    # EE orientation that makes the leg axis the top axis; the remaining freedom (turning about that axis) is used to point
    # the gripper's approach direction radially away from the robot base
    Ral = _align(Rl[:, 1], at)
    Re0 = Ral @ Re
    a0 = Re0[:, 2]
    if np.hypot(a0[0], a0[1]) > 0.2:
        want = np.arctan2(pt[1], pt[0]) + np.deg2rad(P["insert_heading_deg"])
        Re0 = from_axis_angle(at * wrap(want - np.arctan2(a0[1], a0[0]))) @ Re0
    Rpart = Re0 @ Re.T                      # rotation applied to the hand+leg
    h_tip = TOP_BOSS_TOP + P["insert_clear"]
    tip0 = pl + Rl[:, 1] * LEG_STUD_TIP
    pe0 = (pt + at * h_tip) + Rpart @ (pe - tip0)
    roll, q7p = _plan_roll(robot, P, pe0, Re0)
    robot.note("leg_upright_plan", dict(roll=float(roll), q7_pred=float(q7p)))
    yield from _fly(robot, P, pe0, Re0, roll, rot_speed=P["rot_speed"], timeout=90)

    def measure():
        st = leg_in_top(robot, P)
        return st["tip"], st["a"], st["pm"] + st["am"] * h_tip, st["am"]

    wmin = P["leg_grip_min"]
    for attempt in range(2):
        yield from _servo_held(robot, P, measure, P["fine_speed"], P["align_tol"], P["align_ang_tol"], P["align_timeout"], wmin)
        robot.stage("leg_insert")
        why, st = yield from _insert(robot, P, lambda: leg_in_top(robot, P), NOM_LEG_P[2] + LEG_STUD_TIP + 0.004,
                                     P["insert_timeout"], wmin)
        robot.note("leg_insert", dict(end=why, rem=st["rem"], lat=float(np.linalg.norm(st["lat"])), attempt=attempt))
        if st["rem"] <= P["insert_rem_ok"] or why == "lost" or robot.gripper_width() < wmin:
            break
        robot.stage("leg_upright")      # sitting on the rim: lift and align again
        yield from _move(robot, P, robot.ee_pos() + st["am"] * 0.02, speed=0.015)
    robot.stage("leg_release")
    robot.set_target(robot.ee_pos(), robot.ee_rot())
    yield from robot.open_gripper()
    yield from robot.wait(2)
    Re = robot.ee_rot()
    yield from _move(robot, P, robot.ee_pos() - Re[:, 2] * P["release_retreat"], Re)
    st = leg_in_top(robot, P)
    robot.note("leg_rem_released", st["rem"])
    robot.note("leg_tilt_released", _angle(st["a"], st["am"]))
    return _leg_standing_in_hole(robot, P)


def _leg_collar_grasp(robot, P, first):
    """open; go to the collar of the standing leg (approach along the leg axis); wind joint 7 back; close."""
    yield from robot.open_gripper()
    pl, Rl = robot.part_pose(LEG)
    a = Rl[:, 1]
    if a[2] < 0.8:      # do not follow a badly tilted leg with the wrist
        a = _unit(0.5 * a + 0.5 * Z)
    g = pl + Rl[:, 1] * P["leg_screw_grasp_y"]
    R = ee_frame(-a, finger_dir(robot.ee_rot()))
    if first:
        yield from _move(robot, P, g + a * 0.06, R)
    yield from _move(robot, P, g, R, speed=0.02, tol=0.003)
    yield from _rewind(robot, P, g, a, 2 * (P["q7_limit"] - P["q7_margin"]) + 0.3)
    pl, Rl = robot.part_pose(LEG)
    g = pl + Rl[:, 1] * P["leg_screw_grasp_y"]
    yield from _move(robot, P, g, robot.ee_rot(), speed=P["fine_speed"], tol=0.002, timeout=10)
    w = yield from robot.close_gripper()
    robot.note("leg_screw_grasp_width", w)
    return P["leg_screw_grip_min"] < w < P["leg_screw_grip_max"]


def _base_grasp_rot(robot, P, near):
    """EE rotation for the hub grasp whose finger axis is the base diagonal closest to the direction `near`."""
    pb, Rb = robot.part_pose(BASE)
    best = None
    for k in range(4):
        ang = np.deg2rad(P["base_diag_deg"]) + k * np.pi / 2
        dg = Rb[:, 0] * np.cos(ang) + Rb[:, 1] * np.sin(ang)
        if best is None or np.dot(dg, near) > np.dot(best, near):
            best = dg
    return ee_frame(-Rb[:, 2], best)


def _pick_base(robot, P):
    """top-down hub grasp along a diagonal, with the yaw (out of 4 equivalent ones) that leaves the longest screw stroke."""
    pb, Rb = robot.part_pose(BASE)
    ab = Rb[:, 2]
    robot.note("base_tilt_at_pick", _angle(ab, Z))
    if ab[2] < 0.3:
        robot.note("base_unsupported_pose", True)
        return False
    yield from robot.open_gripper()
    d = float(np.sign(P["screw_dir"]))
    lim = P["q7_limit"] - P["q7_margin"]
    g = pb + ab * P["base_grasp_dz"]
    pre = g + ab * P["base_pre_dz"]
    pl = robot.part_pos(LEG)
    dbear2 = np.arctan2(pl[1], pl[0]) - np.arctan2(pre[1], pre[0])
    if P["base_insert_yaw"] is None:
        dyaws = [0.0]
    else:
        dy = wrap(float(P["base_insert_yaw"]) - base_in_leg(robot, P)["yaw"])
        dyaws = [dy, dy - 2 * np.pi, dy + 2 * np.pi]
    best = None
    for k in range(4):
        ang = np.deg2rad(P["base_diag_deg"]) + k * np.pi / 2
        R = ee_frame(-ab, Rb[:, 0] * np.cos(ang) + Rb[:, 1] * np.sin(ang))
        r0 = _roll_to(robot, R)
        for roll in (r0, r0 - 2 * np.pi, r0 + 2 * np.pi):
            q_pick = _q7_pred(robot, P, pre, roll)
            if abs(q_pick) > lim:
                continue
            for dyaw in dyaws:      # yaw turn of the held base between pick and insertion
                # (yaw change = -roll for a downward gripper; plus the change of bearing from the pick to the leg)
                q_pred = q_pick + P["q7_yaw_sign"] * (dyaw - dbear2)
                if abs(q_pred) > lim:
                    continue
                room = lim - P["q7_yaw_sign"] * d * q_pred    # how far joint 7 can still go in the screwing direction
                if best is None or room > best[0] + 1e-6 or (abs(room - best[0]) <= 1e-6 and abs(roll) < abs(best[2])):
                    best = (room, R, roll, dyaw)
    if best is None:
        R = _base_grasp_rot(robot, P, finger_dir(robot.ee_rot()))
        best = (0.0, R, _roll_to(robot, R), dyaws[0])
    room, R, roll, dyaw = best
    P["_base_dyaw"] = float(dyaw)
    robot.note("base_pick_plan", dict(room=float(room), roll=float(roll), dyaw=float(dyaw)))
    yield from _fly(robot, P, pre, R, roll)
    pb, Rb = robot.part_pose(BASE)
    R = _base_grasp_rot(robot, P, finger_dir(robot.ee_rot()))
    g = pb + Rb[:, 2] * P["base_grasp_dz"]
    yield from _move(robot, P, g, R, speed=0.015, tol=0.002)
    w = yield from robot.close_gripper()
    robot.note("base_grasp_width", w)
    if not (P["base_grip_min"] < w < P["base_grip_max"]):
        return False
    # lift straight up to carrying height: stud tip above the leg end
    pl, Rl = robot.part_pose(LEG)
    z_goal = (pl + Rl[:, 1] * LEG_END)[2] + P["base_carry_clear"] - BASE_STUD_TIP + P["base_grasp_dz"]
    z0 = robot.part_pos(BASE)[2]
    pe = robot.ee_pos()
    lift = max(z_goal - pe[2], 0.05)
    yield from _move(robot, P, pe + Z * lift, R)
    return robot.part_pos(BASE)[2] - z0 > 0.5 * lift and robot.gripper_width() > P["base_grip_min"]


def _base_regrasp(robot, P):
    """open, lift above the arms, turn back a few quarter turns, come down on a diagonal again, close.
    The free base keeps turning slowly on the thread by its own weight, and the pads only fit between the arms within a
    few degrees, so the hover and the descent track the measured base pose every step; a blocked descent or a bad grasp
    width is retried."""
    yield from robot.open_gripper()
    for _ in range(6):
        if robot.gripper_width() > robot.max_width - 0.003:
            break
        yield
    pb, Rb = robot.part_pose(BASE)
    ab = Rb[:, 2]
    up = pb + ab * (P["base_grasp_dz"] + P["base_regrasp_lift"])
    yield from _move(robot, P, up, robot.ee_rot(), speed=0.02, tol=0.003, timeout=12)
    yield from _rewind(robot, P, up, ab, int(P["base_rewind_quarters"]) * np.pi / 2)
    for attempt in range(3):
        still = 0
        for _ in range(25):       # hover: line up with the nearest diagonal
            pb, Rb = robot.part_pose(BASE)
            R = _base_grasp_rot(robot, P, finger_dir(robot.ee_rot()))
            up = pb + Rb[:, 2] * (P["base_grasp_dz"] + P["base_regrasp_lift"])
            robot.step_toward(up, R, speed=0.015, rot_speed=0.15)
            yield
            good = rot_angle(robot.ee_rot(), R) < 0.035 and np.linalg.norm((robot.ee_pos() - up)[:2]) < 0.002
            still = still + 1 if good else 0
            if still >= 2:
                break
        hist = []
        for _ in range(22):       # descend, still tracking
            pb, Rb = robot.part_pose(BASE)
            R = _base_grasp_rot(robot, P, finger_dir(robot.ee_rot()))
            g = pb + Rb[:, 2] * P["base_grasp_dz"]
            h = float(np.dot(robot.ee_pos() - g, Rb[:, 2]))
            if h < 0.0015:
                break
            hist.append(h)
            if len(hist) > 5 and hist[-6] - h < 0.0008:
                break               # blocked (pads on top of the arms)
            robot.step_toward(g, R, speed=0.008, rot_speed=0.15)
            yield
        pb, Rb = robot.part_pose(BASE)
        h = float(np.dot(robot.ee_pos() - (pb + Rb[:, 2] * P["base_grasp_dz"]), Rb[:, 2]))
        if h < 0.004:
            robot.set_target(robot.ee_pos(), robot.ee_rot())
            w = yield from robot.close_gripper()
            if P["base_grip_min"] < w < P["base_grip_max"]:
                return True
            yield from robot.open_gripper()
        robot.note("base_regrasp_retries", robot.notes.get("base_regrasp_retries", 0) + 1)
        pb, Rb = robot.part_pose(BASE)
        up = pb + Rb[:, 2] * (P["base_grasp_dz"] + P["base_regrasp_lift"])
        yield from _move(robot, P, up, robot.ee_rot(), speed=0.02, tol=0.003, timeout=10)
    return False


# ---------------------------------------------------------------------------------------------------------------- policy
def policy(robot, **kw):
    """round_table: leg into top, base onto leg. Keyword arguments override DEFAULTS (see the module docstring)."""
    P = dict(DEFAULTS)
    unknown = [k for k in kw if k not in P]
    if unknown:
        robot.note("unknown_kw", unknown)
    P.update({k: v for k, v in kw.items() if k in P})

    robot.stage("settle")
    yield from robot.open_gripper()
    yield from robot.wait(P["settle_steps"])

    if int(P["brace_top"]) > 0:
        yield from _brace_top(robot, P)

    # ------------------------------------------------------------------ leg -> top
    leg_ok = leg_in_top(robot, P)["ok"]
    in_hole = _leg_standing_in_hole(robot, P)
    for attempt in range(int(P["retries"])):
        if leg_ok or in_hole:
            break
        robot.stage("leg_pick")
        robot.note("leg_attempts", attempt + 1)
        axis_up = robot.part_rot(LEG)[2, 1]
        if axis_up < -0.5:
            robot.note("leg_upside_down", True)   # stud up: not handled
            break
        if axis_up > 0.7:
            held = yield from _pick_leg_standing(robot, P)
        else:
            held = yield from _pick_leg_lying(robot, P)
        if not held:
            yield from robot.open_gripper()
            yield from _move(robot, P, robot.ee_pos() + Z * 0.05)
            continue
        in_hole = yield from _leg_to_hole(robot, P)

    if in_hole and not leg_ok:
        robot.stage("leg_regrasp")
        got = False
        for attempt in range(int(P["retries"])):
            got = yield from _leg_collar_grasp(robot, P, first=True)
            if got:
                break
        if got:
            robot.stage("leg_screw")
            def leg_regrasp():
                for k in range(3):
                    if (yield from _leg_collar_grasp(robot, P, first=(k > 0))):
                        return True
                    robot.note("leg_regrasp_retries", robot.notes.get("leg_regrasp_retries", 0) + 1)
                return False

            leg_ok = yield from _screw(robot, P, "leg_screw", lambda: leg_in_top(robot, P), leg_regrasp,
                                       P["leg_extra_turn"], seat_rem=P["leg_seat_rem"])
        robot.stage("leg_done")
        robot.set_target(robot.ee_pos(), robot.ee_rot())
        yield from robot.open_gripper()
        Re = robot.ee_rot()
        yield from _move(robot, P, robot.ee_pos() - Re[:, 2] * 0.06, Re)
    robot.note("leg_ok", bool(leg_ok))
    if not leg_ok and not _leg_standing_in_hole(robot, P):
        robot.stage("gave_up_leg")      # the base needs an upright leg in the top
        return

    # ------------------------------------------------------------------ base -> leg
    base_ok = base_in_leg(robot, P)["ok"]
    for attempt in range(int(P["retries"])):
        if base_ok:
            break
        robot.stage("base_pick")
        robot.note("base_attempts", attempt + 1)
        held = yield from _pick_base(robot, P)
        if not held:
            yield from robot.open_gripper()
            yield from _move(robot, P, robot.ee_pos() + Z * 0.05)
            continue

        robot.stage("base_align")
        h_tip = LEG_END + P["base_carry_clear"] * 0.6

        def measure():
            st = base_in_leg(robot, P)
            return st["tip"], st["a"], st["pm"] + st["am"] * h_tip, st["am"]

        dyaw = P.get("_base_dyaw", 0.0)
        if abs(dyaw) > 0.05:    # turn the held base to the wanted insertion yaw on the way to the leg
            c, a, cg, ag = measure()
            pe, Re = robot.ee_pos(), robot.ee_rot()
            yield from _fly(robot, P, pe + (cg - c), rot_z(dyaw) @ Re, -dyaw if Re[2, 2] < 0 else dyaw, timeout=60)
        why, st = "none", base_in_leg(robot, P)
        robot.note("base_yaw_at_insert", st["yaw"])
        wmin = P["base_grip_min"]
        for sub in range(2):
            yield from _servo_held(robot, P, measure, P["speed"], 0.01, 0.1, 60, wmin)       # coarse, fast
            yield from _servo_held(robot, P, measure, P["fine_speed"], P["align_tol"], P["align_ang_tol"], P["align_timeout"], wmin)
            robot.stage("base_insert")
            why, st = yield from _insert(robot, P, lambda: base_in_leg(robot, P), NOM_BASE_P[1] + BASE_STUD_TIP + 0.004,
                                         P["insert_timeout"], wmin)
            robot.note("base_insert", dict(end=why, rem=st["rem"], lat=float(np.linalg.norm(st["lat"])), attempt=sub))
            if st["rem"] <= P["insert_rem_ok"] or why == "lost" or robot.gripper_width() < wmin:
                break
            robot.stage("base_align")
            yield from _move(robot, P, robot.ee_pos() + st["am"] * 0.02, speed=0.015)
        if robot.gripper_width() < P["base_grip_min"]:
            robot.note("base_lost", robot.t)   # lost the base on the way: pick it up again wherever it is
            yield from robot.open_gripper()
            yield from _move(robot, P, robot.ee_pos() + Z * 0.05)
            continue

        robot.stage("base_screw")
        base_ok = yield from _screw(robot, P, "base_screw", lambda: base_in_leg(robot, P),
                                    lambda: _base_regrasp(robot, P), P["base_extra_turn"])
        robot.stage("base_done")
        robot.set_target(robot.ee_pos(), robot.ee_rot())
        yield from robot.open_gripper()
        yield from _move(robot, P, robot.ee_pos() + Z * P["final_lift"])
        st = base_in_leg(robot, P)
        if not base_ok and st["rem"] < P["insert_rem_ok"] and _angle(st["a"], st["am"]) < 0.3:
            break       # it sits on the leg but the test did not pass: picking it up again would not help
    robot.note("base_ok", bool(base_ok))
    robot.stage("done" if (leg_ok and base_ok) else "gave_up")
    yield from robot.open_gripper()
