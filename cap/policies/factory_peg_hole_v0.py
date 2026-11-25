"""Code-as-Policies for `factory_peg_hole` (Factory rectangular peg, 16 mm, "tight"), version 0.

NOT YET RUN IN THE SIMULATOR. Everything below was derived from the source, the meshes and one probe of the initial state
(cap/notes/probe_factory_peg_hole.txt); the generator logic was exercised only against a kinematic stub on CPU.

Plan (stage names in brackets; budget = 200 control steps)
----------------------------------------------------------
 1. [approach]   Wait `settle_steps` (the parts are spawned ~9 mm above the table and drop), then move the open gripper to
                 a point above the standing peg, yawed so the fingers close across the peg's 10 mm thickness. The goal is
                 recomputed from the measured peg pose every step.
 2. [descend]    Lower until the fingertip centre is `grasp_h` above the peg's bottom face.
 3. [grasp]      Close. Gripper width is recorded (expected ~0.010; ~0.016 would mean the finger axis assumption is wrong).
 4. [lift]       Straight up until the peg's bottom is `hover_h` above the plate's top face.
 5. [transport]  Rate-limited move, but the goal is expressed for the PEG: at each step the end-effector target is the
                 pose that would put the measured peg frame on the measured hole frame (same yaw, axis parallel to the
                 hole axis, tip `hover_h` above the plate). In-grasp offset and tilt are therefore compensated.
 6. [align]      Fine servo with integral action on the same peg-space error (command += gain * error), until the tip is
                 within `align_tol` of the hole axis, yaw within `yaw_tol`, tilt within `tilt_tol` for `align_hold` steps.
 7. [insert]     Lower the commanded peg height (slowly near the hole mouth, faster once engaged) while continuing the
                 lateral / yaw servo until the tip is `engage_depth` inside. The command never leads the measurement by
                 more than `z_ahead` (peg space) / `insert_lead_z` (end-effector space): that is the only force limit.
    [wiggle]     If the height stops decreasing for `stall_steps`, reduce the downward lead and superimpose a growing
                 spiral (`wiggle_amp`, `wiggle_pitch`) and a yaw dither (`wiggle_yaw`) on the lateral target (before engagement) or on
                 the commanded position (after engagement). When progress resumes the offset reached is kept as a bias.
 8. [release]    When the peg's bottom is within `done_h` of the plate's bottom: open, retreat upward. [done]
 Failure stages: [abort_peg_fallen], [miss] and [lost_peg] (both retried while time allows), [timeout_insert].

Geometry (derived on CPU from the OBJ vertex lists and the env source; lengths in mm)
-------------------------------------------------------------------------------------
 * Part order: FactoryPegHole.parts = [FactoryHole(conf["factory_peg"], 0), FactoryPeg(conf["factory_hole"], 1)]. The class
   names are swapped but name and URDF come from the config entry, so part 0 = "factory_peg" (peg URDF, spawn y = +0.05),
   part 1 = "factory_hole" (spawn y = -0.05). This agrees with the probe. pairs_to_assemble = [(0, 1)].
 * Peg (factory_rectangular_peg_16mm_tight_subdiv_3x.obj): box x in [-8, 8], y in [-5, 5], z in [0, 50]. The ORIGIN IS THE
   CENTRE OF THE BOTTOM FACE, the long axis is local z. Vertical edges are rounded (radius ~0.4: x levels 7.6..8.0), the
   end faces have NO chamfer (only 9 z levels, 0 and 50 are full faces). Spawned upright (R = yaw only).
 * Hole (factory_rectangular_hole_16mm_subdiv_3x.obj): a PLATE 25 x 25 x 9 (z in [0, 9], origin = centre of the bottom
   face) with a rectangular THROUGH hole x in [-8.11, 8.11], y in [-5.08, 5.08]; no chamfer. Clearance per side: 0.11 in x,
   0.08 in y. A pure yaw error d grows the peg's footprint by ~8*d in y, so yaw must be within ~0.01 rad (0.6 deg) and the
   lateral error within ~0.08 for a clean entry: hence the defaults align_tol = 0.15 mm, yaw_tol = 0.006 rad.
 * Both parts are FREE bodies (default_asset_options, no fix_base_link), density 500: peg ~4 g, plate ~2 g. Friction:
   parts 0.25 (factory override), table 0.10. Collision: SDF, resolution 256; physx contact_offset 2 mm; factory tasks run
   dt = 1/120 with 4 substeps. So the plate slides and turns very easily when the peg touches it.
 * Reset (FurnitureRLSimEnv._reset_part_poses): each part gets +-10 mm in x and y and +-45 deg yaw, impulse multipliers
   0.001 (none). The relative yaw to remove is therefore up to +-90 deg.
 * Success test (_reward): rel = inv(T_peg) @ T_hole must match an "assembled" pose. No file matches
   assets_no_tags/furniture/scans/json/factory_peg_hole/assembly*.json (the json directory only has mug_rack), so the
   furniture class falls back to the IDENTITY: the two origins must coincide. Tolerances: |x| <= 10, |y| <= 5, |z| <= 10
   (config "assembled_pos_threshold", in the peg frame), and every row of the relative rotation with cosine >= 0.94
   (Furniture.ori_bound; +-19.9 deg of relative yaw). Consequences:
     - ONLY relative yaw ~0 counts. The 180 deg flipped insertion fits physically but is never rewarded -> `rel_yaw` = 0.
     - z: the peg's bottom must be within 10 mm of the plate's bottom, and the plate is 9 mm thick. THE REWARD THEREFORE
       FIRES WHEN THE TIP IS <= 1 mm ABOVE THE PLATE'S TOP FACE, roughly aligned (5 mm, 20 deg) - before any insertion, and
       also for a peg resting on top of the plate. This policy still performs the real insertion; the env's success
       flag alone does not show that it happened (check the note "final_dz" / the final part poses instead).
 * Wrist: at the start the gripper yaw is ~45 deg with joint 7 ~0, and joint 7 has +-166 deg. The grasp yaw is chosen
   among the two finger-symmetric candidates to minimise the largest excursion from the initial yaw over grasp + insert;
   with +-45 deg on both parts the excursion is at most 90 deg.
 * Timing: the env sets one joint target per control step (q + pinv(J) * full pose error) and lets the PD run for 0.1 s.

Assumptions not verified in the simulator, most damaging first, and the experiment that settles each
----------------------------------------------------------------------------------------------------
 A1. Position control can get a chamferless peg into an 0.08-0.11 mm clearance. The SDF contact (2 mm contact offset,
     256 cells) may be softer or stickier than the nominal geometry. Experiment: 16 envs, trace part poses; plot
     dz = (peg - hole) . hole_z against step; look at where it stalls (9 mm = on top, 0..9 = jammed) and at the notes
     "align_lat", "align_yaw", "wiggles", "final_dz".
 A2. The servo converges to 0.15 mm / 0.006 rad through the diff-IK + PD (steady-state offsets, stiction of the peg in
     the fingers). Experiment: histogram of note "align_steps" and of the final stage; if many end in the align
     time-out, sweep align_gain (0.3-0.8), align_tol (0.1-0.4 mm), yaw_tol.
 A3. Pressing with the default leads (insert_lead_z = 3 mm, z_ahead = 2 mm) is neither too weak to overcome friction in
     the hole nor strong enough to make the peg slip in the grasp or shoot the 2 g plate away. Experiment: sweep
     insert_lead_z in {1.5, 3, 5} mm and insert_speed; watch note "slip" (change of peg position in the gripper frame).
 A4. The fingers open along the gripper y axis (FINGER_AXIS). If they open along x, the peg is grasped across its 16 mm
     width instead (still workable). Experiment: note "grasp_width": ~0.010 = as assumed, ~0.016 = flip
     `finger_axis` to "x".
 A5. The peg stays upright after the 9 mm drop at reset and is not knocked over by the approach. Experiment: count
     final stage "abort_peg_fallen" and note "peg_up_at_grasp".
 A6. The fingertip centre placed `grasp_h` = 30 mm above the peg's bottom leaves the finger pads clear of the plate
     (9 mm) at full depth and gives a firm hold. Finger pad extent below the TCP was not measured. Experiment: sweep
     grasp_h in {22, 30, 38} mm; look for dz stalling at the same height in every env (fingers on the plate).
 A7. While the peg is engaged the plate follows it, so lateral correction is switched off after `engage_depth`; the
     wiggle then moves the gripper itself. Experiment: compare engage_depth 1.5 mm with 20 mm (= servo on all the way).
 A8. Wrist sign / range: the yaw excursion logic assumes the initial pose is mid-range for joint 7. Experiment: note
     "yaw_excursion" against max |joint 7| in the trace.
 A9. Step budget: nominal count is about 25 (approach + grasp) + 25 (lift + transport) + 15 (align) + 30 (insert).
     Experiment: stage_log time stamps.
"""
import numpy as np

from cap.runtime import rot_z, axis_angle, from_axis_angle, rot_angle, down_rot, wrap, yaw_of

PEG, HOLE = "factory_peg", "factory_hole"
PEG_LEN = 0.050  # peg length along its local z; origin = centre of the bottom face
PLATE_T = 0.009  # thickness of the hole plate; origin = centre of its bottom face
UP = np.array([0.0, 0.0, 1.0])

DEFAULTS = dict(
    # --- grasp
    finger_axis="y",      # gripper axis along which the fingers open (assumption A4)
    grasp_axis="y",       # peg axis the fingers close along: "y" = across the 10 mm thickness, "x" = across the 16 mm width
    grasp_h=0.030,        # fingertip centre above the peg's bottom face (m)
    approach_clear=0.015,  # fingertip centre above the peg's top face while approaching (m)
    settle_steps=3,       # wait for the parts to drop onto the table
    approach_speed=0.03, approach_lead=0.05, approach_timeout=35,
    descend_speed=0.015, descend_timeout=15,
    grasp_min_width=0.004,  # closed further than this = nothing between the fingers
    max_attempts=2, retry_min_steps_left=90,
    # --- transport
    hover_h=0.005,        # peg tip above the plate's top face during transport / alignment (m). Keep > 0.001 (see reward)
    lift_speed=0.02, lift_timeout=12,
    transport_speed=0.02, transport_rot_speed=0.15, transport_lead=0.03, transport_timeout=40,
    transport_tol=0.002, transport_yaw_tol=0.05,
    rel_yaw=0.0,          # required yaw of the peg relative to the hole (only 0 is rewarded)
    # --- fine alignment
    align_tol=0.00015, yaw_tol=0.006, tilt_tol=0.012, align_hold=2, align_timeout=30,
    align_gain=0.6, align_rot_gain=0.6, align_max_step=0.003, align_max_rot=0.06, align_lead=0.01, align_rot_lead=0.2,
    # --- insertion
    entry_speed=0.0007,   # commanded descent per step until the tip is engage_depth inside (m/step)
    insert_speed=0.0015,  # commanded descent per step once engaged
    z_ahead=0.002,        # the commanded peg height never leads the measured one by more than this
    insert_lead_z=0.003,  # the commanded gripper z never leads the measured one by more than this (bounds the push force)
    insert_lead_xy=0.004,
    engage_depth=0.0015,  # tip this far below the plate's top face = engaged: lateral / yaw servo off
    final_h=-0.0005,      # commanded final height of the peg's bottom above the plate's bottom
    done_h=0.0015,        # measured height at which the insertion is declared complete
    accept_h=0.004,       # engaged, stalled for long and below this height: accept as seated
    insert_timeout=110,
    # --- stall / wiggle
    stall_steps=5, progress_eps=0.0002,
    wiggle_amp=0.0005,    # largest radius of the search spiral (m); the spiral restarts from the centre beyond it
    wiggle_pitch=0.00015,  # distance between successive turns of the spiral (m)
    wiggle_step=0.00015,  # arc length travelled along the spiral per control step (m)
    wiggle_yaw=0.008, wiggle_yaw_rate=0.7,  # yaw dither: amplitude (rad) and phase advance per step (rad)
    wiggle_lead_z=0.0015,  # downward lead of the gripper command while searching (lighter push than insert_lead_z)
    # --- release
    release=True, retreat=0.04,
    lost_dist=0.012,      # peg moved this far in the gripper frame since the grasp = lost
)


# ------------------------------------------------------------------------------------------------------------ small helpers
def _clip(v, m):
    n = float(np.linalg.norm(v))
    return v if n <= m or n < 1e-12 else v * (m / n)


def _finger_yaw_offset(axis):
    """heading of the gripper's `axis` minus the yaw argument of down_rot (x axis: 0, y axis: -90 deg).
    This is the single place that encodes which gripper axis the fingers open along."""
    return 0.0 if axis == "x" else -np.pi / 2


def _grasp_yaw(peg_rot, yaw0, turn, P):
    """down_rot yaw for the grasp. Fingers along peg `grasp_axis`; of the two symmetric candidates pick the one whose
    excursion from the initial gripper yaw `yaw0`, over the grasp and the later rotation by `turn`, is smallest."""
    peg_axis_heading = yaw_of(peg_rot) + (0.0 if P["grasp_axis"] == "x" else np.pi / 2)
    base = peg_axis_heading - _finger_yaw_offset(P["finger_axis"])
    best = None
    for k in (0, 1):
        a = float(wrap(base + k * np.pi - yaw0))  # reached from the start by the shortest rotation
        cost = max(abs(a), abs(a + turn))
        if best is None or cost < best[0]:
            best = (cost, yaw0 + a)
    return best[1], best[0]


class _Rel(object):
    """Measured peg pose relative to the hole (all a policy is allowed to see)."""

    def __init__(self, robot, rel_yaw=0.0):
        self.pp, self.Rp = robot.part_pose(PEG)
        self.ph, self.Rh = robot.part_pose(HOLE)
        self.zh = self.Rh[:, 2]
        self.R_des = self.Rh @ rot_z(rel_yaw)
        d = self.pp - self.ph
        self.dz = float(d @ self.zh)                 # peg bottom above plate bottom, along the hole axis
        self.lat_vec = d - self.dz * self.zh         # lateral offset of the peg tip from the hole axis
        self.lat = float(np.linalg.norm(self.lat_vec))
        Rr = self.R_des.T @ self.Rp
        self.yaw = float(np.arctan2(Rr[1, 0], Rr[0, 0]))
        self.tilt = float(np.arccos(np.clip(Rr[2, 2], -1.0, 1.0)))


def _ee_goal(robot, p_des, R_des):
    """End-effector pose that puts the measured peg frame at (p_des, R_des), assuming the grasp is rigid."""
    pp, Rp = robot.part_pose(PEG)
    pe, Re = robot.ee_pos(), robot.ee_rot()
    dR = R_des @ Rp.T
    return p_des + dR @ (pe - pp), dR @ Re, dR


def _track(robot, goal_fn, speed, rot_speed, tol, rot_tol, timeout, lead=0.03, rot_lead=0.4, done_fn=None):
    """Like Robot.move_to, but the goal (pos, rot) is recomputed by goal_fn() at every step."""
    for _ in range(int(timeout)):
        pos, rot = goal_fn()
        p, R = robot.ee_pos(), robot.ee_rot()
        if done_fn is not None:
            if done_fn():
                return True
        elif np.linalg.norm(pos - p) < tol and rot_angle(R, rot) < rot_tol:
            return True
        c = robot.cmd_pos + _clip(pos - robot.cmd_pos, speed)
        c = p + _clip(c - p, lead)
        w = _clip(axis_angle(rot @ robot.cmd_rot.T), rot_speed)
        Rc = from_axis_angle(w) @ robot.cmd_rot
        Rc = from_axis_angle(_clip(axis_angle(Rc @ R.T), rot_lead)) @ R
        robot.set_target(c, Rc)
        yield
    return False


def _servo_step(robot, p_des, R_des, gain, rot_gain, max_step, max_rot, lead_xy, lead_z, rot_lead, lateral=True):
    """One step of the integral servo in peg space: move the COMMAND by gain * (pose error of the peg), then bound how
    far the command leads the measured gripper pose. lateral=False: only the vertical part of the position error."""
    p_t, _, dR = _ee_goal(robot, p_des, R_des)
    pe, Re = robot.ee_pos(), robot.ee_rot()
    e = p_t - pe
    if not lateral:
        e = UP * e[2]
    c = robot.cmd_pos + _clip(gain * e, max_step)
    d = c - pe
    d_xy = _clip(np.array([d[0], d[1], 0.0]), lead_xy)
    c = pe + d_xy + UP * float(np.clip(d[2], -lead_z, lead_z))
    w = _clip(rot_gain * axis_angle(dR), max_rot)
    Rc = from_axis_angle(w) @ robot.cmd_rot
    Rc = from_axis_angle(_clip(axis_angle(Rc @ Re.T), rot_lead)) @ Re
    robot.set_target(c, Rc)


def _spiral(k, pitch, step):
    """k-th point (radius, angle) of an Archimedean spiral walked at constant arc length `step` per point."""
    a = pitch / (2 * np.pi)
    ang = np.sqrt(2.0 * k * step / a)
    return a * ang, ang


def _upright(Rp):
    """Peg orientation with the same heading but its long axis vertical (minimal rotation)."""
    z = Rp[:, 2]
    ax = np.cross(z, UP)
    s = float(np.linalg.norm(ax))
    if s < 1e-9:
        return Rp
    return from_axis_angle(ax / s * np.arcsin(min(1.0, s))) @ Rp


def _grasp_offset(robot):
    """Peg origin in the gripper frame."""
    return robot.ee_rot().T @ (robot.part_pos(PEG) - robot.ee_pos())


# ------------------------------------------------------------------------------------------------------------------ stages
def _pick(robot, P, yaw0):
    robot.stage("approach")
    robot.set_gripper(False)
    yield from robot.wait(P["settle_steps"])
    pp, Rp = robot.part_pose(PEG)
    up = float(Rp[2, 2])
    robot.note("peg_up_at_start", up)
    if up < 0.9:
        robot.stage("abort_peg_fallen")
        return "fallen"
    ph, Rh = robot.part_pose(HOLE)
    turn = float(wrap(yaw_of(Rh) + P["rel_yaw"] - yaw_of(Rp)))  # rotation the peg will need about z
    yaw_g, exc = _grasp_yaw(Rp, yaw0, turn, P)
    robot.note("yaw_excursion", float(exc))
    robot.note("peg_turn", turn)
    R_g = down_rot(yaw_g)
    above = PEG_LEN - P["grasp_h"] + P["approach_clear"]

    def goal_above():
        p, R = robot.part_pose(PEG)
        return p + R[:, 2] * P["grasp_h"] + UP * above, R_g

    yield from _track(robot, goal_above, P["approach_speed"], 0.2, 0.004, 0.05, P["approach_timeout"],
                      lead=P["approach_lead"])

    robot.stage("descend")

    def goal_grasp():
        p, R = robot.part_pose(PEG)
        return p + R[:, 2] * P["grasp_h"], R_g

    yield from _track(robot, goal_grasp, P["descend_speed"], 0.1, 0.002, 0.03, P["descend_timeout"], lead=0.02)
    robot.note("peg_up_at_grasp", float(robot.part_rot(PEG)[2, 2]))
    if robot.part_rot(PEG)[2, 2] < 0.9:
        robot.stage("abort_peg_fallen")
        return "fallen"

    robot.stage("grasp")
    w = yield from robot.close_gripper()
    robot.note("grasp_width", float(w))
    if w < P["grasp_min_width"]:
        robot.stage("miss")
        return "miss"
    return "ok"


def _carry(robot, P):
    """lift, transport, align. Returns "ok" (aligned or align time-out: insertion is attempted either way) or "lost_peg"."""
    off0 = _grasp_offset(robot)

    def lost():
        return np.linalg.norm(_grasp_offset(robot) - off0) > P["lost_dist"] or robot.gripper_width() < P["grasp_min_width"]

    robot.stage("lift")
    r = _Rel(robot, P["rel_yaw"])
    need = (r.ph[2] + PLATE_T + P["hover_h"] + 0.003) - r.pp[2]
    if need > 0:
        yield from robot.move_rel([0.0, 0.0, need], speed=P["lift_speed"], tol=0.003, timeout=P["lift_timeout"])
    if lost():
        robot.stage("lost_peg")
        return "lost_peg"

    robot.stage("transport")
    h = PLATE_T + P["hover_h"]

    def goal():
        r = _Rel(robot, P["rel_yaw"])
        p_t, R_t, _ = _ee_goal(robot, r.ph + r.zh * h, r.R_des)
        return p_t, R_t

    def near():
        r = _Rel(robot, P["rel_yaw"])
        return r.lat < P["transport_tol"] and abs(r.yaw) < P["transport_yaw_tol"] and abs(r.dz - h) < 0.003

    yield from _track(robot, goal, P["transport_speed"], P["transport_rot_speed"], 0.0, 0.0, P["transport_timeout"],
                      lead=P["transport_lead"], done_fn=lambda: near() or lost())
    if lost():
        robot.stage("lost_peg")
        return "lost_peg"

    robot.stage("align")
    t0, hold = robot.t, 0
    for _ in range(int(P["align_timeout"])):
        r = _Rel(robot, P["rel_yaw"])
        ok = r.lat < P["align_tol"] and abs(r.yaw) < P["yaw_tol"] and r.tilt < P["tilt_tol"] and abs(r.dz - h) < 0.002
        hold = hold + 1 if ok else 0
        if hold >= P["align_hold"]:
            break
        if lost():
            robot.stage("lost_peg")
            return "lost_peg"
        _servo_step(robot, r.ph + r.zh * h, r.R_des, P["align_gain"], P["align_rot_gain"], P["align_max_step"],
                    P["align_max_rot"], P["align_lead"], P["align_lead"], P["align_rot_lead"])
        yield
    r = _Rel(robot, P["rel_yaw"])
    robot.note("align_steps", int(robot.t - t0))
    robot.note("align_ok", bool(hold >= P["align_hold"]))
    robot.note("align_lat", r.lat)
    robot.note("align_yaw", r.yaw)
    robot.note("align_tilt", r.tilt)
    robot.note("slip_before_insert", float(np.linalg.norm(_grasp_offset(robot) - off0)))
    return "ok"


def _insert(robot, P):
    robot.stage("insert")
    off0 = _grasp_offset(robot)
    r = _Rel(robot, P["rel_yaw"])
    h_cmd = r.dz
    best, t_prog = r.dz, robot.t
    bias = np.zeros(3)      # lateral offset of the target kept from earlier wiggles
    off = np.zeros(3)
    wig_n, wig_k, wig_total, anchor = 0, 0, 0, None
    result = "timeout_insert"
    for _ in range(int(P["insert_timeout"])):
        r = _Rel(robot, P["rel_yaw"])
        if np.linalg.norm(_grasp_offset(robot) - off0) > P["lost_dist"] or robot.gripper_width() < P["grasp_min_width"]:
            result = "lost_peg"
            break
        engaged = r.dz < PLATE_T - P["engage_depth"]
        if r.dz <= P["done_h"]:
            result = "inserted"
            break
        if r.dz < best - P["progress_eps"]:
            best, t_prog = r.dz, robot.t
            if wig_n:
                bias, wig_n, wig_k, anchor = off.copy(), 0, 0, None
        stalled = robot.t - t_prog >= P["stall_steps"]
        if engaged and r.dz < P["accept_h"] and robot.t - t_prog >= 3 * P["stall_steps"]:
            result = "seated"
            break

        # commanded peg height: ramps down, never more than z_ahead below the measured height
        speed = P["insert_speed"] if (engaged or r.dz > PLATE_T + 0.0015) else P["entry_speed"]
        h_cmd = max(P["final_h"], max(h_cmd - speed, r.dz - P["z_ahead"]))
        lead_z = P["insert_lead_z"]
        yaw_d = 0.0
        if stalled:
            robot.stage("wiggle")
            wig_n += 1
            wig_total += 1
            wig_k += 1
            rad, ang = _spiral(wig_k, P["wiggle_pitch"], P["wiggle_step"])
            if rad > P["wiggle_amp"]:  # covered the disc: start again from the centre
                wig_k = 0
                rad, ang = 0.0, 0.0
            sp = rad * (np.cos(ang) * r.Rh[:, 0] + np.sin(ang) * r.Rh[:, 1])
            off = bias + sp
            yaw_d = P["wiggle_yaw"] * np.sin(P["wiggle_yaw_rate"] * wig_n)
            lead_z = P["wiggle_lead_z"]
        else:
            robot.stage("insert")
            off = bias

        if not engaged:
            # servo the measured peg tip onto the hole axis (+ search offset) while descending
            R_des = r.R_des @ rot_z(yaw_d)
            _servo_step(robot, r.ph + off + r.zh * h_cmd, R_des, P["align_gain"], P["align_rot_gain"],
                        P["align_max_step"], P["align_max_rot"], P["insert_lead_xy"], lead_z, P["align_rot_lead"])
        else:
            # engaged: the plate follows the peg, so no lateral correction; keep the peg vertical and push down
            R_des = _upright(r.Rp) @ rot_z(yaw_d)
            _servo_step(robot, r.pp + UP * (h_cmd - r.dz), R_des, P["align_gain"], P["align_rot_gain"],
                        P["align_max_step"], P["align_max_rot"], P["insert_lead_xy"], lead_z, P["align_rot_lead"],
                        lateral=False)
            if stalled:
                if anchor is None:
                    anchor = robot.cmd_pos.copy()
                c = robot.cmd_pos.copy()
                c[:2] = anchor[:2] + (off - bias)[:2]
                robot.set_target(c)
        yield
    r = _Rel(robot, P["rel_yaw"])
    robot.note("final_dz", r.dz)
    robot.note("final_lat", r.lat)
    robot.note("final_yaw", r.yaw)
    robot.note("min_dz", float(min(best, r.dz)))
    robot.note("wiggles", int(wig_total))
    robot.note("slip", float(np.linalg.norm(_grasp_offset(robot) - off0)))
    robot.note("insert_result", result)
    return result


def _release(robot, P):
    robot.stage("release")
    robot.set_target(robot.ee_pos(), robot.ee_rot())  # drop the stored lead before letting go
    yield from robot.open_gripper(width=0.03, timeout=10)
    yield from robot.move_rel([0.0, 0.0, P["retreat"]], speed=0.02, timeout=15)


# ------------------------------------------------------------------------------------------------------------------ policy
def policy(robot, **kw):
    P = dict(DEFAULTS)
    unknown = sorted(set(kw) - set(P))
    if unknown:
        raise TypeError("factory_peg_hole_v0: unknown keyword argument(s) %s" % unknown)
    P.update(kw)
    yaw0 = yaw_of(robot.ee_rot())  # gripper yaw at the start: joint 7 is near the middle of its range here
    t_begin = robot.t
    result = "none"
    for attempt in range(int(P["max_attempts"])):
        robot.note("attempts", attempt + 1)
        if attempt > 0:
            # recover: let go, rise above the parts, try again
            robot.stage("retry")
            yield from robot.open_gripper(timeout=8)
            z_safe = max(robot.part_pos(PEG)[2], robot.part_pos(HOLE)[2]) + PEG_LEN + 0.03
            p = robot.ee_pos()
            if p[2] < z_safe:
                yield from robot.move_to([p[0], p[1], z_safe], speed=0.03, timeout=10)
        result = yield from _pick(robot, P, yaw0)
        if result == "ok":
            result = yield from _carry(robot, P)
        if result == "ok":
            result = yield from _insert(robot, P)
        if result in ("inserted", "seated", "fallen", "timeout_insert"):
            break
        if 200 - (robot.t - t_begin) < P["retry_min_steps_left"]:
            break
    robot.note("result", result)
    if result in ("inserted", "seated"):
        if P["release"]:
            yield from _release(robot, P)
        robot.stage("done")
    elif result == "timeout_insert":
        robot.stage("timeout_insert")
    elif result == "lost_peg":
        robot.stage("lost_peg")
    elif result == "miss":
        robot.stage("miss")
