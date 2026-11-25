"""mug_rack v2 -- Code-as-Policies controller: pick the mug by its rim and hang it by the handle on a peg of the rack.

v2 = v1 + [nudge]: when the mug lies on its side and the planner finds no feasible candidate (rim facing the robot, or no
reachable hanging pose from the graspable rim angles), push the rim end of the mug sideways with the closed fingers so that it
turns about the vertical, then plan again (at most max_nudges times, not after t_nudge_max). On the 19 held-out scenes of v1 with a lying mug and no
feasible plan (v1: 9 successes) the first version of the nudge gave 16 successes. v1 went ahead with its best
infeasible candidate and failed in about half of those scenes. Everything else is v1.


v1 = v0 debugged in the simulator on development scenes (random scenes, seeds 1-3). Results, 400 steps:
  v0 zero-shot 14/32 (seed 1);  v1 32/32 (seed 1, 32 envs), 121/128 (seed 2), 121/128 (seed 3).
Changes from v0 (each from a failure bin seen in the traces):
  * [settle] wait until both parts are at rest before planning: the reset impulse keeps them sliding / spinning for up to
    ~10 steps (mug yaw changed by up to 270 deg, rack by 50 deg / 4 cm after step 0), so v0 planned for the wrong scene
    (wrist ran into the joint 7 stop, wrong cluster, arm hit the rack).
  * the hand first rises to approach_z, crosses, then descends to the pregrasp pose: the straight line of v0 swept the
    fingertips (start height 0.09-0.15) through the rim (0.13) and knocked the mug over in ~20 % of the scenes.
  * a mug lying on its side (the reset impulse topples it in ~10 % of the scenes; also after a knock) is grasped with the
    same rim pinch: candidates over rim angle x approach tilt (15 / 30 / 45 deg off the cup axis so that the hand clears
    the table: box model of the open gripper, table_clear), then hung directly. Works when the rim does not face the robot.
  * after the lift the cluster is re-planned from the current joints with the MEASURED grasp transform (note "replan").
  * the lift ends at least lift_z_min high (a mug picked up lying would otherwise hit the table while it is reoriented).
  * the servo command leads the measured pose by servo_lead x speed (the arm closes ~40 % of the error per step); free
    wrist turns use rot_speed_free. The policy's own success check uses 5 mm on every axis (sim_config.py).
  * new stages: settle, abort_part_off_table (the impulse throws the mug off the table in ~2-3 % of the scenes),
    abort_mug_pose, abort_no_grasp; note "fail" = pregrasp_knock when the mug was disturbed before the grasp.
Remaining failures (14 of 256): 7 mug off the table at reset; 6 lying mugs whose rim faces the robot or that lie where no
  candidate is kinematically feasible (the planner then tries its best infeasible candidate and a joint hits its stop);
  1 mug that slid under the hand during the reset, was tipped by the first upward move and then lost in the regrasp.
The text below is the v0 design document (geometry and plan are unchanged; "Unverified assumptions" are now mostly
settled: the rim pinch holds (slip ~1 mm / 1 deg), fingers open along EE y, predicted and measured joint margins agree
when the plan is made from the settled scene, the threading offsets work (rack moved 0.0 mm in almost all successes)).

Plan (stage names in brackets)
------------------------------
1. [plan]      From the measured mug pose, rack pose and joint angles, enumerate (rim grasp angle phi, finger flip,
               assembled-pose cluster) and predict the joint trajectory of the env's differential IK along the whole
               waypoint chain with a small Franka kinematic model (q += pinv(J) * rate-limited pose step, as in
               controllers/diffik.py). Score = min(1.5, joint-limit margin / joint_margin, forearm-to-pole clearance /
               arm_clear) - penalties (grasp angle away from "opposite the handle", high peg); take the best feasible
               candidate (the best infeasible one if there is none: note "plan" says so).
2. [pregrasp]  Open the gripper, move above the chosen rim point with the grasp orientation (approach axis tilted by
               grasp_tilt_deg so that the finger pads are flush with the flared wall).
3. [grasp]     Slide down along the wall until the fingertip centre is grasp_depth below the rim (one finger inside the cup,
               one outside), re-centre on the wall from the current mug pose, close. Check the gripper width.
4. [lift]      Measure the grasp transform G (EE pose in the mug frame; from here on every EE target is computed from the
               measured G, so whatever happened while closing is absorbed). Lift, check that the mug came along.
5. [reorient] [carry]  Turn the mug into its hanging orientation in place (far from the rack), then translate (with a
               detour if the straight line would pass the rack pole) to the carry pose in front of the peg tip.
6. [align]     Closed loop on the measured mug pose relative to the measured rack pose: servo the mug to the pre-insert
               pose (peg axis through the middle of the handle opening, handle insert_clear beyond the peg tip).
7. [insert]    Servo the mug along the peg axis until the handle is seat_s before its final station (peg still in the
               middle of the opening). The progress along the path only advances while the mug is close to the path.
8. [seat]      Servo the mug along a straight line down / in to the assembled relative pose (plus a 1.5-2 mm stand-off so
               that nothing presses on the rack). The env reward fires the first time the relative pose is inside the
               tolerance, which happens on this line ~2.5 mm before the mug would touch anything.
9. [hold] [release] [retreat]  Short hold, open the gripper (the mug drops ~2 mm onto the peg and leans on the pole,
               which is again an assembled pose), pull the fingers out along the approach axis.
   The final stage is "done_hung" / "done_not_hung" according to the policy's own check of the relative pose against the
   cluster medoids (it never reads the reward). A lost grasp goes to [regrasp] and restarts from 1 (max_attempts,
   t_giveup; final stage "failed_<where>" if that does not help). "abort_*": rack not upright / mug not standing.

Geometry (derived from the meshes with numpy: area-weighted surface samples, slices, circle and line fits, KD-tree distances)
----------------------------------------------------------------------------------------------------------------------------
Mug (assets_no_tags/furniture/scans/mesh/mug_rack/muggood/muggood.obj; local y = cup axis, up when standing, origin on the
bottom plane):
  * height 0.1305; cup axis at local (x, z) = (0.0054, 0.0178) (circle fits of horizontal slices agree within 0.5 mm);
    outer radius 0.0315 at the bottom, 0.0345 at y = 0.04, 0.0388 at y = 0.10, 0.0465 at the rim -> wider than the 0.07
    gripper everywhere except the bottom 2 cm (0.063-0.066): the body cannot be grasped across its diameter.
  * the scan is a closed shell with a shallow cavity: floor at y = 0.077-0.093 (deepest opposite the handle), i.e. the
    cavity is 0.037-0.054 deep; wall 3.5-4 mm thick near the rim. The wall flares: mid-surface radius
    r(d) = 0.0443 - 0.275 d at depth d below the rim (15.4 deg from the axis) -> rim pinch with the fingers tilted 15.4 deg.
  * handle: centred at -138.9 deg in the local (x, z) plane (u = (-0.754, 0, -0.657)), 15.5 mm wide (+-7.7 mm
    tangentially), strap ~6 mm thick, attached at y = 0.044 and y = 0.108-0.117, reaching 0.072 from the axis. The opening
    is a triangle in the (radial, y) plane: body wall at radial 0.037-0.040, inner face of the strap from radial 0.050
    (y = 0.055) to 0.0655 (y = 0.095), closed at the top at y = 0.108.
  * mass ~36 g (density 100 x 3.56e-4 m^3), part friction 0.15.
Rack (mugrack2/mugrack2.obj; local y up, origin on the bottom plane): octagonal base 0.14 across and 0.03 thick; square pole
  22.4 mm wide with its axis at local (x, z) = (0.0077, -0.0545), 0.406 tall; TWO pegs, ~9 mm thick, rising ~31 deg:
    low  peg: axis direction (0.8134, 0.5177, 0.2654), tip at (0.0708, 0.1993, -0.0333)
    high peg: axis direction (-0.7117, 0.5095, 0.4836), tip at (-0.0463, 0.2982, -0.0166)
  mass ~47 g, friction 0.15: the rack slides or tips at the slightest push.
  At the measured initial rack pose (local x -> base +y, local z -> base +x) the low peg points to base (+0.21, +0.83), i.e.
  towards the mug's side of the table, the high peg to base (+0.53, -0.68).
Assembled relative poses (25 files assets_no_tags/furniture/scans/json/mug_rack/assembly*.json; rel = inv(rack) @ mug)
  form 4 clusters = 2 pegs x 2 ways round ("a" / "b": on which side of the peg the cup body leans against the pole). In all
  of them the mug hangs freely: the peg sits in the top outer corner of the handle opening (radial ~0.059, y ~0.102 in the
  mug frame; the peg axis is NOT the handle's tangential direction but 17-20 deg off it, in mug coordinates
  (radial 0.03, y 0.30, tangential +-0.95)), cup axis ~50 deg from vertical (rim up, handle on top), body touching the
  pole. This is the pendulum equilibrium (centre of mass under the hanging point), so a released mug stays there.
  ASSEMBLED holds the medoid of each cluster (spread inside a cluster <= 3 mm; low_a has two members 9.6 mm away in x).
Success test (FurnitureRLSimEnv._reward, furniture/furniture.py, controllers/control_utils.py):
  |rel position - assembled position| <= (10, 5, 10) mm along the rack axes (y = vertical is the tight one) AND every ROW
  of the relative rotation has cosine >= 0.94 with the same row of the assembled rotation, for ANY of the 25 poses.
  MugRack does not override the thresholds and the pair is not position-only. The reward is given the first time this
  holds -- also while the gripper still holds the mug.
Threading path (mesh clearance maps, mug vs rack surface samples): putting the mug at the assembled pose shifted by
  +7 mm along u and +12 mm along the cup axis (seat_du, seat_dy) places the peg in the middle of the handle opening; sliding
  that pose along the peg axis keeps >= 7 mm between mug and rack from 12 mm before the final station outwards (closer in,
  the cup body approaches the pole); the handle is clear of the peg tip 60 mm out. The straight line from there to the
  stand-off target keeps >= 1.5 mm; the stand-off target itself (final_up, final_out) is 1.1-1.6 mm from the rack.
Gripper (franka_panda.urdf): the fingers slide along the hand y axis (k_ee_link has the hand orientation), the pads are
  17.5 x 18.5 mm centred on the TCP, each finger is driven independently with a constant +-13 N (no position coupling), the
  hand is 0.20 wide along y. Box model of hand + fingers against the rack samples: at every assembled pose and every phi
  in 100..260 deg the hand stays >= 4 cm and the fingers >= 2 cm from the rack and >= 2 cm above the table.
Kinematics: fk_jac below (joint origins from the URDF) reproduces the probe (joints -> EE (0.614, -0.001, 0.156), same
  rotation). Predictions for the measured scene: low_a needs the hand between the robot base and the rack and runs into
  the joint 4 limit; low_b (rim away from the robot, gripper pointing back towards the robot ~65 deg from vertical) is
  reachable with ~0.6 rad margin, but the forearm then reaches over the 0.41 m pole: grasping opposite the handle
  (phi 180) the forearm axis passes ~8 cm from the top of the pole, with phi 120 and the fingers flipped ~15 cm -- the
  planner therefore weighs that clearance. For rack yaw within +-45 deg and mug yaw within +-40 deg of the measured poses
  every case had a candidate with margin >= 0.25 rad and clearance >= 0.089 m (the tight ones are rack yaw -25..-35 deg);
  over the full 360 deg of either yaw some cluster was always reachable, hence peg="auto" plans over all four.
Kinematic stand-in results (not physics!): ~40 random scenes (rack / mug yaw up to +-180 deg, +-4 cm, 5 deg / 3 mm grasp
  slip): the success test was met in all of them after 62-125 steps, measured joint margins matched the predicted ones,
  mug-rack distance >= 35 mm in [carry] and >= 1.5 mm in [insert]/[seat]; it also coped with 40 % tracking per step, with
  the rack shifting 15 mm / 5 deg during [insert], and with a dropped mug (regrasp).

Unverified assumptions, ranked by how likely they are to break the first run (with the experiment that settles each)
--------------------------------------------------------------------------------------------------------------------
 1. Acquiring the rim pinch: closing two independent 13 N fingers on a 3.5 mm flared wall of a 36 g mug standing on a
    table with friction 0.1 does not shove or tip the mug before both pads touch (the TCP is centred on the wall
    mid-surface so they should arrive together), the pads end up flush (grasp_tilt_deg), and the fingers do open along
    EE y (finger_axis, taken from the URDF). Experiment: 8 envs, '{"max_attempts": 1}', --trace; read notes "grasp_width"
    (expect 0.003-0.006; 0 or ~0.07 means wrong finger axis or a miss -> finger_axis="x") and "grasp_mug_shift_mm", and in
    the trace the mug tilt after closing. Knobs: grasp_depth 0.015-0.028, grasp_tilt_deg 8-20, speed_grasp.
 2. The pinch then holds the mug rigidly while it is turned ~65 deg from vertical and servoed (friction of the finger
    pads on a part with friction 0.15 is unknown to me). Experiment: same run, notes "slip_carry_mm" / "slip_carry_deg"
    and how many envs end in failed_carry / failed_lift. The servo absorbs slow slip; a mug that swings freely about the
    finger axis would need a different grasp angle (grasp_phi_deg, so that the pinch axis is horizontal when hanging).
 3. The arm does not touch the rack. The forearm reaches over the pole whenever the chosen cluster has the rim facing away
    from the robot (low_b / high_a, i.e. near the measured rack pose); my check is only "forearm axis and wrist points
    >= arm_clear from the pole axis" with link radii guessed at ~6 cm. Experiment: 128 envs with peg="low_b", "high_a" and
    "auto"; look for the rack pose jumping during [carry]/[align] in the traces ("rack_moved_mm" only covers
    [align]..[hold]) and compare success. Knobs: arm_clear, high_peg_penalty, grasp_phi_range_deg.
 4. The diff-IK joint prediction matches the simulator well enough that the chosen candidate stays off the joint limits
    (the env's IK has no limit avoidance; the prediction integrates the same minimum-norm rule but with ideal tracking).
    Experiment: compare note "plan".margin with note "min_joint_margin" per env. Knob: joint_margin.
 5. Threading: the offsets above keep the handle off the peg in the simulator too (the physics uses a 512^3 SDF of the
    mesh; the rack is free and weighs 47 g). Experiment: note "rack_moved_mm" and the traces of the rack pose during
    [insert]/[seat]; sweep seat_dy 0.008-0.016, seat_s 0.008-0.02, speed_insert, insert_lat_tol.
 6. Servo behaviour through the real controller: commanding (measured EE pose + gain x rigid correction of the measured mug
    error) converges without oscillation at 10 Hz with PD joint tracking. Experiment: notes "align_err_mm",
    "align_err_deg", "insert_reached", "seat_reached"; traces of the mug error. Knobs: servo_gain, servo_rot_speed.
 7. Tolerance at the stand-off target: 2.5 mm of the 5 mm vertical budget is used on purpose (final_up, final_out), the
    servo stops within final_pos_tol = 1.5 mm; if the policy's own check fails there it moves on to the medoid pose
    (final_touch), and releasing lets the mug settle into the hung pose. Experiment: envs that end "done_hung" but
    without env reward, or "done_not_hung" (notes "final_err_mm", "final_min_row_cos", "end_err_mm").
 8. Scene assumptions: after the reset impulses the mug is standing on the table and the rack is upright (otherwise
    abort_*), and the parts have stopped moving at step 0 (the plan is made once from the step-0 poses; grasp and peg
    targets are recomputed from current poses later). Experiment: count abort_* stages, compare part poses at steps 0 / 5.
 9. Timing: 85-150 control steps in the stand-in (pregrasp ~10, grasp ~10, lift 4, reorient ~12, carry ~10, align ~6,
    insert ~12, seat ~6, hold 4, release ~8), inside 400. Planning costs 0.1-0.2 s of CPU per env at step 0 (numpy).
10. Not modelled at all: the carried mug or the hand against the high peg / upper pole other than the pole detour and
    the end-pose checks; arm self-collision; the fixture (far from both parts at the measured poses).

Keyword arguments: every uncertain number is in DEFAULTS. Example:
    python -m cap.run mug_rack mug_rack_v0 --max-steps 400 --kw '{"peg": "low_b", "grasp_depth": 0.024}'
"""
import numpy as np

from cap.runtime import axis_angle, from_axis_angle, rot_angle, down_rot

DEFAULTS = dict(
    # --- which assembled pose
    peg="auto",                 # "auto" (all four clusters), "low", "high", or one of "low_a", "low_b", "high_a", "high_b"
    high_peg_penalty=0.10,      # score penalty for using the high peg
    # --- rim grasp (angles about the cup axis, measured from the handle; 180 = opposite the handle)
    grasp_phi_deg=180.0, grasp_phi_range_deg=60.0, grasp_phi_step_deg=30.0,
    phi_penalty=0.10,           # score penalty per 60 deg away from grasp_phi_deg
    grasp_depth=0.020,          # fingertip centre below the rim, along the wall [m]
    grasp_tilt_deg=15.4,        # tilt of the approach axis away from the cup axis (wall flare)
    finger_axis="y",            # EE axis the fingers open along ("y" from the URDF; "x" to flip the assumption)
    pregrasp_clear=0.030,       # fingertip clearance above the rim at the pregrasp pose [m]
    grasp_width_min=0.0015, grasp_width_max=0.030,   # accepted gripper width after closing on the wall
    lift_height=0.08,
    # --- path to the peg (offsets of the MUG, in the rack frame unless noted)
    insert_clear=0.015,         # gap between the peg tip and the handle at the pre-insert pose [m]
    carry_back=0.04, carry_up=0.02,   # carry pose = pre-insert pose + this far out (horizontal, along the peg) / up
    seat_du=0.007, seat_dy=0.012,     # mug-frame offset (along handle direction u / cup axis y) that puts the peg in the
                                      # middle of the handle opening instead of its top outer corner
    seat_s=0.012,                     # ... and this far before the final station along the peg axis (body off the pole)
    final_up=0.0015, final_out=0.002, # stand-off of the final target: up, and along the peg axis away from the pole
    final_touch=True,                 # if the policy's own check fails at the stand-off target, go on to the medoid pose
    pole_safe=0.17,             # the middle of the cup keeps this horizontal distance from the pole axis in the carry [m]
    # --- speeds (per 0.1 s control step)
    speed_free=0.025, speed_grasp=0.012, speed_carry=0.020, rot_speed=0.10, rot_speed_free=0.2,
    speed_align=0.010, speed_insert=0.006, speed_seat=0.004, servo_rot_speed=0.06,
    servo_gain=0.7,
    insert_lat_tol=0.004, insert_rot_tol=0.10,   # the insertion only advances while the mug is this close to the path
    final_pos_tol=0.0015, final_rot_tol=0.05,
    hold_steps=4, release=True, retreat_dist=0.07,
    # --- planning
    joint_margin=0.25,          # required predicted distance to every joint limit [rad]
    arm_clear=0.10,             # required distance of forearm / wrist axis points to the rack pole axis [m]
                                # score = min(1.5, margin / joint_margin, clearance / arm_clear) - penalties
    plan_step_pos=0.03, plan_step_rot=0.20,
    # --- retries
    max_attempts=3, t_giveup=300,
    max_nudges=2, t_nudge_max=170, nudge_dist=0.07, nudge_z=0.035, nudge_speed=0.015,
    nudge_transit_z=0.15,       # hand height while crossing to the lying mug (it is at most 0.095 high)
    nudge_yaw_deg=115.0,        # direction of the cup axis (bottom -> rim, base frame) from which lying mugs were graspable in
                                # the development scenes; the nudge turns the mug the short way towards it
    approach_z=0.23,            # the hand travels to the mug at this fingertip-centre height (rim is at 0.13)
    lying_phi_step_deg=20.0, lying_phi_range_deg=80.0,   # rim grasp angles tried when the mug lies on its side
    lying_tilts_deg=(15.4, 30.0, 45.0),                  # approach tilts tried for a lying mug (steeper = hand off the table)
    lift_z_min=0.20,            # the lift ends with the fingertip centre at least this high
    table_clear=0.008,          # lowest allowed point of the (box model of the) open gripper above the table [m]
    settle_max=25,              # wait at most this many steps for the parts to stop moving after the reset impulse
    servo_lead=2.5,             # servo command runs this many x speed ahead of the measured pose (arm closes ~40 %/step)
)

# ---------------------------------------------------------------------------------------------- geometry (see docstring)
_Y = np.array([0.0, 1.0, 0.0])
MUG_C = np.array([0.0054, 0.0, 0.0178])            # cup axis (local x, z), on the bottom plane
MUG_RIM = 0.1305
MUG_HANDLE_ANG = np.radians(-138.93)               # direction of the handle in the local (x, z) plane
MUG_U = np.array([np.cos(MUG_HANDLE_ANG), 0.0, np.sin(MUG_HANDLE_ANG)])
WALL_R0, WALL_SLOPE = 0.0443, 0.275                # wall mid-surface radius = R0 - SLOPE * depth below the rim
HANDLE_C = MUG_C + 0.060 * MUG_U + 0.100 * _Y      # about where the peg sits in the handle opening
HANDLE_HALF_W = 0.0077
MUG_MID = MUG_C + 0.065 * _Y                       # middle of the cup (everything of the mug is within ~0.085 of it)

POLE_XZ = np.array([0.0077, -0.0545])              # rack frame
POLE_TOP = 0.406
PEGS = {
    "low": dict(p=np.array([0.0474, 0.1845, -0.0409]), a=np.array([0.8134, 0.5177, 0.2654]), t_tip=0.0288),
    "high": dict(p=np.array([-0.0265, 0.2840, -0.0300]), a=np.array([-0.7117, 0.5095, 0.4836]), t_tip=0.0278),
}
# medoid of each cluster of inv(rack pose) @ mug pose, rows of [R | p]
_ASSEMBLED_RAW = {
    "low_a": [[-0.11074, 0.18426, 0.97662, 0.02486], [-0.7069, 0.67612, -0.20772, 0.07144], [-0.69859, -0.71338, 0.05538, -0.00086]],
    "low_b": [[0.76668, -0.26948, -0.58274, 0.07375], [-0.33139, 0.6113, -0.71868, 0.08234], [0.54989, 0.74411, 0.37937, -0.09429]],
    "high_a": [[0.56511, 0.41123, -0.71522, -0.04437], [-0.74444, 0.62785, -0.2272, 0.17453], [0.35562, 0.66083, 0.66094, -0.08149]],
    "high_b": [[-0.91274, -0.40515, 0.05258, -0.00258], [-0.32032, 0.6298, -0.70764, 0.1806], [0.25358, -0.66273, -0.70462, 0.02146]],
}
ASSEMBLED_POS_TOL = np.array([0.005, 0.005, 0.005])   # sim_config.py overrides config.py: 5 mm on every axis
ASSEMBLED_ROW_COS = 0.94


def _orth(R):
    u, _, vt = np.linalg.svd(R)
    return u @ vt


ASSEMBLED = {}
for _k, _v in _ASSEMBLED_RAW.items():
    _v = np.array(_v)
    ASSEMBLED[_k] = (_v[:, 3].copy(), _orth(_v[:, :3]))


def _unit(v):
    return v / max(np.linalg.norm(v), 1e-12)


# ------------------------------------------------------------------------- Franka kinematic model (planning only, numpy)
def _tx(xyz, roll):
    c, s = np.cos(roll), np.sin(roll)
    T = np.eye(4)
    T[:3, :3] = [[1, 0, 0], [0, c, -s], [0, s, c]]
    T[:3, 3] = xyz
    return T


_H = np.pi / 2
_JT = [_tx((0, 0, 0.333), 0), _tx((0, 0, 0), -_H), _tx((0, -0.316, 0), _H), _tx((0.0825, 0, 0), _H),
       _tx((-0.0825, 0.384, 0), -_H), _tx((0, 0, 0), _H), _tx((0.088, 0, 0), _H)]
_TEE = np.eye(4)   # link7 -> k_ee_link: hand joint (z 0.107, yaw -45 deg) then 0.103399 along z
_TEE[:3, :3] = [[np.cos(-np.pi / 4), -np.sin(-np.pi / 4), 0], [np.sin(-np.pi / 4), np.cos(-np.pi / 4), 0], [0, 0, 1]]
_TEE[2, 3] = 0.107 + 0.103399
Q_LO = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
Q_HI = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])


def fk_jac(q):
    """EE position, rotation, 6x7 geometric Jacobian (base frame) and the points [elbow end of the forearm axis,
    wrist centre, joint 7, flange]."""
    T = np.eye(4)
    ax, org = [], []
    for i in range(7):
        T = T @ _JT[i]
        c, s = np.cos(q[i]), np.sin(q[i])
        Rz = np.eye(4)
        Rz[0, 0], Rz[0, 1], Rz[1, 0], Rz[1, 1] = c, -s, s, c
        T = T @ Rz
        ax.append(T[:3, 2].copy())
        org.append(T[:3, 3].copy())
    flange = T[:3, 3] + 0.107 * T[:3, 2]
    T = T @ _TEE
    p = T[:3, 3].copy()
    J = np.zeros((6, 7))
    for i in range(7):
        J[:3, i] = np.cross(ax[i], p - org[i])
        J[3:, i] = ax[i]
    return p, T[:3, :3].copy(), J, [org[4] - 0.384 * ax[4], org[4], org[6], flange]


def joint_margin(q):
    return float(min((q - Q_LO).min(), (Q_HI - q).min()))


def _pole_dist(pts, pk, Rk):
    """distance of base-frame points to the rack pole axis segment."""
    loc = (np.asarray(pts) - pk) @ Rk
    dy = loc[:, 1] - np.clip(loc[:, 1], 0.0, POLE_TOP)
    return np.sqrt((loc[:, 0] - POLE_XZ[0]) ** 2 + (loc[:, 2] - POLE_XZ[1]) ** 2 + dy ** 2)


def predict(q, waypoints, rack=None, step_pos=0.03, step_rot=0.20, max_iter=150):
    """Integrate the env's differential IK (minimum-norm joint step for a rate-limited pose step) through EE waypoints.
    Returns dict(ok, margin (min distance to a joint limit along the way), clear (min arm-to-pole distance), q, why)."""
    q = np.array(q, dtype=np.float64)
    margin, clear = joint_margin(q), np.inf
    p, R, J, pts = fk_jac(q)
    for pw, Rw in waypoints:
        done = False
        for _ in range(int(max_iter)):
            dp = pw - p
            w = axis_angle(Rw @ R.T)
            n, a = np.linalg.norm(dp), np.linalg.norm(w)
            if n < 1.5e-3 and a < 8e-3:
                done = True
                break
            v = np.concatenate([dp * min(1.0, step_pos / max(n, 1e-9)), w * min(1.0, step_rot / max(a, 1e-9))])
            dq = np.linalg.lstsq(J, v, rcond=None)[0]
            if np.abs(dq).max() > 0.8:
                return dict(ok=False, margin=min(margin, 0.0), clear=clear, q=q, why="singular")
            q = q + dq
            margin = min(margin, joint_margin(q))
            if margin < 0:
                j = int(np.argmin(np.minimum(q - Q_LO, Q_HI - q))) + 1
                return dict(ok=False, margin=margin, clear=clear, q=q, why="limit_j%d" % j)
            p, R, J, pts = fk_jac(q)
            if rack is not None:
                seg = [pts[0] + t * (pts[1] - pts[0]) for t in (0.0, 0.25, 0.5, 0.75, 1.0)] + [pts[2], pts[3]]
                clear = min(clear, float(_pole_dist(seg, rack[0], rack[1]).min()))
        if not done:
            return dict(ok=False, margin=min(margin, 0.0), clear=clear, q=q, why="unreachable")
    return dict(ok=True, margin=margin, clear=clear, q=q, why="")


# ----------------------------------------------------------------------------------------------- grasp and target poses
def ee_rot_from(approach, open_dir, finger_axis="y"):
    """EE rotation with z = approach direction and the finger opening axis along open_dir (the ONE place that encodes
    which EE axis the fingers move along)."""
    z = _unit(np.asarray(approach, dtype=np.float64))
    o = np.asarray(open_dir, dtype=np.float64)
    o = _unit(o - (o @ z) * z)
    if finger_axis == "y":
        y = o
        x = np.cross(y, z)
    else:
        x = o
        y = np.cross(z, x)
    return np.column_stack([x, y, z])


def grasp_in_mug(phi, flip, depth, tilt, finger_axis="y"):
    """Rim pinch at angle phi (rad, about the cup axis, from the handle): EE rotation and TCP position in the mug frame."""
    a = MUG_HANDLE_ANG + phi
    r = np.array([np.cos(a), 0.0, np.sin(a)])
    approach = -_Y - np.tan(tilt) * r            # down along the flared wall (inwards while going down)
    R = ee_rot_from(approach, -r if flip else r, finger_axis)
    p = MUG_C + (WALL_R0 - WALL_SLOPE * depth) * r + (MUG_RIM - depth) * _Y
    return R, p


def mug_targets(cluster, P):
    """Mug poses in the RACK frame for the chosen assembled cluster: dict name -> position, plus the rotation and the
    insertion length."""
    pc, Rc = ASSEMBLED[cluster]
    peg = PEGS[cluster.split("_")[0]]
    a = _unit(peg["a"])
    ah = _unit(np.array([a[0], 0.0, a[2]]))
    centre = Rc @ (P["seat_du"] * MUG_U + P["seat_dy"] * _Y)
    t_handle = float(((Rc @ HANDLE_C + pc) - peg["p"]) @ a)
    L = peg["t_tip"] - t_handle + HANDLE_HALF_W + P["insert_clear"]
    over = pc + centre + P["seat_s"] * a
    pre = pc + centre + L * a
    return dict(R=Rc, axis=a, L=L, medoid=pc.copy(),
                final=pc + P["final_out"] * a + P["final_up"] * _Y,
                over=over, pre=pre,
                carry=pre + P["carry_back"] * ah + P["carry_up"] * _Y)


def to_base(p_rack, R_rack, pk, Rk):
    return pk + Rk @ p_rack, Rk @ R_rack


def ee_for_mug(pm, Rm, G):
    """EE pose that puts the mug at (pm, Rm) given the grasp transform G = (EE rotation, EE position) in the mug frame."""
    return pm + Rm @ G[1], Rm @ G[0]


def detour(pa, pb, pk, Rk, r_safe):
    """Via point (list of 0 or 1 positions) so that the straight path pa -> pb keeps r_safe from the pole axis."""
    c = (pk + Rk @ np.array([POLE_XZ[0], 0.0, POLE_XZ[1]]))[:2]
    d = pb[:2] - pa[:2]
    n2 = float(d @ d)
    if n2 < 1e-8:
        return []
    t = float((c - pa[:2]) @ d) / n2
    if t <= 0.02 or t >= 0.98:
        return []
    close = pa[:2] + t * d
    off = close - c
    dist = np.linalg.norm(off)
    if dist >= r_safe:
        return []
    if dist > 1e-3:
        n = off / dist
    else:
        n = _unit(np.array([-d[1], d[0]]))
        if n @ (-c) < 0:
            n = -n                                     # pass on the robot's side
    via = np.array([c[0] + 1.15 * r_safe * n[0], c[1] + 1.15 * r_safe * n[1], pa[2] + t * (pb[2] - pa[2])])
    return [via]


def clusters_for(peg):
    if peg == "auto":
        return ["low_a", "low_b", "high_a", "high_b"]
    if peg in ("low", "high"):
        return [peg + "_a", peg + "_b"]
    if peg in ASSEMBLED:
        return [peg]
    raise ValueError("peg must be auto / low / high / %s" % sorted(ASSEMBLED))


def grasp_waypoints(pm, Rm, G, P):
    """EE poses: pregrasp, grasp, lifted."""
    pe, Re = ee_for_mug(pm, Rm, G)
    back = P["grasp_depth"] + 0.010 + P["pregrasp_clear"]
    lift = max(P["lift_height"], P["lift_z_min"] - pe[2])
    return [(pe - back * Re[:, 2], Re), (pe, Re), (pe + np.array([0.0, 0.0, lift]), Re)]


def approach_waypoints(p_ee, R_ee, pre, P):
    """EE poses from the current pose to the pregrasp pose without sweeping through the mug: up, across, down."""
    z = max(P["approach_z"], pre[0][2])
    out = []
    if p_ee[2] < z - 0.01:
        out.append((np.array([p_ee[0], p_ee[1], z]), R_ee))
    out.append((np.array([pre[0][0], pre[0][1], z]), pre[1]))
    return out


_GRIP_BOXES = [((-0.032, -0.102, -0.105), (0.032, 0.102, -0.036)),      # hand
               ((-0.011, -0.061, -0.045), (0.011, 0.061, 0.0095))]       # both fingers, open


def gripper_min_z(pe, Re):
    """lowest point (base z) of a box model of the open gripper at EE pose (pe, Re)."""
    zmin = np.inf
    for lo, hi in _GRIP_BOXES:
        for x in (lo[0], hi[0]):
            for y in (lo[1], hi[1]):
                for z in (lo[2], hi[2]):
                    zmin = min(zmin, pe[2] + Re[2] @ np.array([x, y, z]))
    return float(zmin)


def mug_state(pm, Rm):
    up = float(Rm[2, 1])
    if up > 0.9 and pm[2] < 0.02:
        return "standing"
    if abs(up) < 0.4 and pm[2] < 0.07:
        return "lying"
    return "other"


def place_waypoints(p_from, cluster, G, pk, Rk, P):
    """EE poses from the lifted pose to the final pose: reorient in place, [detour], carry, pre-insert, over-seat, final.
    The mug is turned into its hanging orientation before it travels, so near the rack it only translates."""
    tg = mug_targets(cluster, P)
    out = []
    for name in ("carry", "pre", "over", "final"):
        pm, Rm = to_base(tg[name], tg["R"], pk, Rk)
        out.append(ee_for_mug(pm, Rm, G))
    R_carry = out[0][1]
    off = (Rk @ tg["R"]) @ (MUG_MID - G[1])          # TCP -> middle of the cup, constant at the carry orientation
    vias = detour(p_from + off, out[0][0] + off, pk, Rk, P["pole_safe"])
    return [(p_from, R_carry)] + [(v - off, R_carry) for v in vias] + out


def make_plan(q0, pm, Rm, pk, Rk, P, ee=None):
    """Choose (phi, flip, cluster). Returns the best candidate dict (feasible or not) and the number of feasible ones."""
    tilt = np.radians(P["grasp_tilt_deg"])
    lying = mug_state(pm, Rm) == "lying"
    rng_, step_ = (P["lying_phi_range_deg"], P["lying_phi_step_deg"]) if lying else (P["grasp_phi_range_deg"], P["grasp_phi_step_deg"])
    n = int(round(rng_ / max(step_, 1e-6)))
    phis = [P["grasp_phi_deg"] + k * step_ for k in range(-n, n + 1)]
    kw = dict(rack=(pk, Rk), step_pos=P["plan_step_pos"], step_rot=P["plan_step_rot"])
    best, n_feasible = None, 0
    tilts = [np.radians(t) for t in P["lying_tilts_deg"]] if lying else [tilt]
    for phi_deg, flip, tilt in [(a, b, c) for a in phis for b in (0, 1) for c in tilts]:
        for _once in (0,):
            G = grasp_in_mug(np.radians(phi_deg), flip, P["grasp_depth"], tilt, P["finger_axis"])
            wg = grasp_waypoints(pm, Rm, G, P)
            if min(gripper_min_z(*wg[0]), gripper_min_z(*wg[1])) < P["table_clear"]:
                continue                                          # the hand would be in the table (lying mug)
            pre = approach_waypoints(ee[0], ee[1], wg[0], P) if ee is not None else []
            r1 = predict(q0, pre + wg, **kw)
            for cl in clusters_for(P["peg"]):
                if r1["ok"]:
                    r2 = predict(r1["q"], place_waypoints(wg[-1][0], cl, G, pk, Rk, P), **kw)
                    margin, clear, ok, why = min(r1["margin"], r2["margin"]), min(r1["clear"], r2["clear"]), r2["ok"], r2["why"]
                else:
                    margin, clear, ok, why = r1["margin"], r1["clear"], False, "grasp_" + r1["why"]
                feasible = bool(ok and margin >= P["joint_margin"] and clear >= P["arm_clear"])
                score = (min(1.5, margin / max(P["joint_margin"], 1e-6), clear / max(P["arm_clear"], 1e-6))
                         - (0.0 if lying else P["phi_penalty"] * abs(phi_deg - P["grasp_phi_deg"]) / 60.0)
                         - (P["high_peg_penalty"] if cl.startswith("high") else 0.0))
                cand = dict(phi_deg=float(phi_deg), flip=flip, tilt_deg=round(float(np.degrees(tilt)), 1), cluster=cl, G=G, feasible=feasible, score=float(score),
                            margin=float(margin), clear=float(clear), why=why)
                n_feasible += feasible
                if best is None or (cand["feasible"], cand["score"]) > (best["feasible"], best["score"]):
                    best = cand
    return best, n_feasible


def choose_cluster(q, p_ee, G, pk, Rk, P):
    """Re-plan the place part from the current joints with the MEASURED grasp transform: best cluster, its score data."""
    best = None
    for cl in clusters_for(P["peg"]):
        r = predict(q, place_waypoints(p_ee, cl, G, pk, Rk, P), rack=(pk, Rk), step_pos=P["plan_step_pos"],
                    step_rot=P["plan_step_rot"])
        score = (min(1.5, r["margin"] / max(P["joint_margin"], 1e-6), r["clear"] / max(P["arm_clear"], 1e-6))
                 - (P["high_peg_penalty"] if cl.startswith("high") else 0.0)) if r["ok"] else -1.0 + r["margin"]
        feasible = bool(r["ok"] and r["margin"] >= P["joint_margin"] and r["clear"] >= P["arm_clear"])
        if best is None or (feasible, score) > (best[0], best[1]):
            best = (feasible, float(score), cl, float(r["margin"]), float(min(r["clear"], 9.0)), r["why"])
    return best


def assembled_error(pm, Rm, pk, Rk, clusters=None):
    """The policy's own estimate of the success test against the cluster medoids: (inside tolerance?, cluster, position
    error vector in the rack frame, smallest row cosine)."""
    p_rel = Rk.T @ (pm - pk)
    R_rel = Rk.T @ Rm
    best = None
    for cl in (clusters or ASSEMBLED):
        pc, Rc = ASSEMBLED[cl]
        dp = p_rel - pc
        cos = float((R_rel * Rc).sum(1).min())
        ok = bool(np.all(np.abs(dp) <= ASSEMBLED_POS_TOL) and cos >= ASSEMBLED_ROW_COS)
        key = (ok, -float(np.abs(dp / ASSEMBLED_POS_TOL).max()) - max(0.0, ASSEMBLED_ROW_COS - cos) * 10)
        if best is None or key > best[0]:
            best = (key, ok, cl, dp, cos)
    return best[1], best[2], best[3], best[4]


# -------------------------------------------------------------------------------------------------------------- policy
def policy(robot, **kw):
    P = dict(DEFAULTS)
    unknown = sorted(set(kw) - set(P))
    if unknown:
        raise ValueError("unknown policy arguments %s (known: %s)" % (unknown, sorted(P)))
    P.update(kw)
    up = np.array([0.0, 0.0, 1.0])
    state = dict(min_margin=np.inf)

    def track():
        state["min_margin"] = min(state["min_margin"], joint_margin(robot.joint_positions()))
        robot.note("min_joint_margin", round(state["min_margin"], 3))

    def mug():
        return robot.part_pose("mug")

    def rack():
        return robot.part_pose("rack")

    def upright(R):
        return float(R[:, 1] @ up) > 0.9

    def grasp_offset(G):
        """how far the TCP is from where the grasp transform says it should be on the mug [m]."""
        pm, Rm = mug()
        return float(np.linalg.norm(Rm.T @ (robot.ee_pos() - pm) - G[1]))

    def held(G):
        return robot.gripper_width() > 0.5 * P["grasp_width_min"] and grasp_offset(G) < 0.03

    def servo(target, G, speed, pos_tol, rot_tol, timeout, path_len=0.0, settle=2):
        """Closed loop on the measured mug pose. target(s) -> (pos, rot) of the mug in the base frame, recomputed every
        step from the current rack pose; s runs 0 -> 1 at `speed` along a path of length path_len (s = 1 at once if 0),
        advancing only while the mug is close to the path. Returns (reached, lost_grasp)."""
        s = 0.0 if path_len > 1e-6 else 1.0
        good = 0
        for _ in range(int(timeout)):
            track()
            if not held(G):
                return False, True
            pm, Rm = mug()
            pt, Rt = target(s)
            ep = pt - pm
            w = axis_angle(Rt @ Rm.T)
            n, a = float(np.linalg.norm(ep)), float(np.linalg.norm(w))
            if s >= 1.0 and n < pos_tol and a < rot_tol:
                good += 1
                if good >= settle:
                    return True, False
            else:
                good = 0
            if s < 1.0 and n < P["insert_lat_tol"] + speed and a < P["insert_rot_tol"]:
                s = min(1.0, s + speed / path_len)
                pt, Rt = target(s)
                ep = pt - pm
                n = float(np.linalg.norm(ep))
            # the rigid motion that takes the mug towards the target (rotation about the mug origin), rate limited
            Rd = from_axis_angle(w * min(P["servo_gain"], P["servo_lead"] * P["servo_rot_speed"] / max(a, 1e-9)))
            dl = ep * min(P["servo_gain"], P["servo_lead"] * speed / max(n, 1e-9))
            pe, Re = robot.ee_pos(), robot.ee_rot()
            robot.set_target(pm + Rd @ (pe - pm) + dl, Rd @ Re)
            yield
        return False, False

    def release_and_back_off():
        Re = robot.ee_rot()
        yield from robot.open_gripper()
        yield from robot.move_to(robot.ee_pos() - P["retreat_dist"] * Re[:, 2], Re, speed=P["speed_grasp"], timeout=25)

    def wait_still():
        """The reset impulse keeps the parts sliding / spinning for up to ~10 steps: wait until both are at rest."""
        last, still = None, 0
        for _ in range(int(P["settle_max"])):
            cur = (mug(), rack())
            if last is not None and all(np.linalg.norm(c[0] - l[0]) < 3e-4 and rot_angle(c[1], l[1]) < 3e-3
                                        for c, l in zip(cur, last)):
                still += 1
                if still >= 2:
                    return
            else:
                still = 0
            last = cur
            yield

    def nudge(pm, Rm, pk):
        """turn a lying mug about the vertical: push its rim end sideways (across the cup axis) with the closed fingers."""
        robot.stage("nudge")
        a = Rm[:, 1] - Rm[2, 1] * up
        a /= np.linalg.norm(a)
        pt = pm + Rm @ np.array([0.0054, 0.105, 0.0178])
        side = np.cross(up, a)
        turn = (np.radians(P["nudge_yaw_deg"]) - np.arctan2(a[1], a[0]) + np.pi) % (2 * np.pi) - np.pi
        d = side if turn > 0 else -side        # pushing the rim end along +side turns the axis counter-clockwise
        start = pt - d * 0.085
        end = pt + d * P["nudge_dist"]
        yaw = np.arctan2(d[1], d[0])
        yaw = yaw - np.pi * np.round(yaw / np.pi)
        R = down_rot(yaw)
        robot.set_gripper(True)
        pe = robot.ee_pos()
        if pe[2] < P["nudge_transit_z"] - 0.01:
            yield from robot.move_to([pe[0], pe[1], P["nudge_transit_z"]], robot.ee_rot(), speed=P["speed_free"], timeout=25)
        yield from robot.move_to([start[0], start[1], P["nudge_transit_z"]], R, speed=P["speed_free"], rot_speed=P["rot_speed_free"], tol=0.01, timeout=50)
        yield from robot.move_to([start[0], start[1], P["nudge_z"]], R, speed=P["speed_free"], tol=0.005, timeout=30)
        yield from robot.move_to([end[0], end[1], P["nudge_z"]], R, speed=P["nudge_speed"], tol=0.004, timeout=25)
        yield from robot.move_to([end[0] - d[0] * 0.02, end[1] - d[1] * 0.02, P["nudge_transit_z"]], R, speed=P["speed_free"], tol=0.01, timeout=25)
        robot.set_gripper(False)

    def attempt(k):
        """One pick-and-hang attempt. Returns "done", "retry", "nudged" or "abort"."""
        # ---------------------------------------------------------------------------------------------------- plan
        robot.stage("settle")
        yield from wait_still()
        robot.stage("plan")
        (pm, Rm), (pk, Rk) = mug(), rack()
        if not upright(Rk):
            robot.stage("abort_rack_not_upright")
            return "abort"
        mstate = mug_state(pm, Rm)
        if pm[2] < -0.05 or pk[2] < -0.05:
            robot.stage("abort_part_off_table")                  # the reset impulse can throw the mug off the table
            return "abort"
        if mstate == "other":
            ok, cl, dp, cos = assembled_error(pm, Rm, pk, Rk)
            robot.stage("done_hung" if ok else "abort_mug_pose")
            return "abort"
        plan, n_feasible = make_plan(robot.joint_positions(), pm, Rm, pk, Rk, P, ee=(robot.ee_pos(), robot.ee_rot()))
        if plan is None:
            robot.note("no_grasp_mug", dict(p=[round(float(x), 3) for x in pm], R=[[round(float(x), 3) for x in r] for r in Rm]))
            robot.stage("abort_no_grasp")
            return "abort"
        if mstate == "lying":
            robot.note("lying_t%d" % robot.t, [round(float(pm[0]), 3), round(float(pm[1]), 3),
                                               round(float(np.degrees(np.arctan2(Rm[1, 1], Rm[0, 1]))), 1), bool(plan["feasible"])])
        if (mstate == "lying" and not plan["feasible"] and state.get("nudges", 0) < P["max_nudges"]
                and robot.t < P["t_nudge_max"]):
            state["nudges"] = state.get("nudges", 0) + 1
            robot.note("nudges", state["nudges"])
            robot.note("nudge_why_%d" % state["nudges"], plan["why"] or "margin")
            yield from nudge(pm, Rm, pk)
            return "nudged"
        robot.note("mug_state_%d" % k, mstate)
        robot.note("plan", dict(attempt=k, tilt_deg=plan["tilt_deg"], cluster=plan["cluster"], phi_deg=plan["phi_deg"], flip=plan["flip"],
                                feasible=plan["feasible"], n_feasible=int(n_feasible), margin=round(plan["margin"], 3),
                                arm_clear=round(min(plan["clear"], 9.0), 3), why=plan["why"]))
        G, cl = plan["G"], plan["cluster"]

        # ------------------------------------------------------------------------------------------------ pregrasp
        robot.stage("pregrasp")
        yield from robot.open_gripper()
        wg = grasp_waypoints(pm, Rm, G, P)
        for pw, Rw in approach_waypoints(robot.ee_pos(), robot.ee_rot(), wg[0], P):
            yield from robot.move_to(pw, Rw, speed=P["speed_free"], rot_speed=P["rot_speed_free"], tol=0.01, rot_tol=0.06,
                                     timeout=50)
        yield from robot.move_to(wg[0][0], wg[0][1], speed=P["speed_free"], rot_speed=P["rot_speed_free"], tol=0.004,
                                 rot_tol=0.04, timeout=50)
        track()
        if mug_state(*mug()) != mstate:
            robot.note("fail", "pregrasp_knock")
            return "retry"

        # --------------------------------------------------------------------------------------------------- grasp
        robot.stage("grasp")
        pm, Rm = mug()
        wg = grasp_waypoints(pm, Rm, G, P)                      # the mug may have been pushed by the reset impulse
        yield from robot.move_to(wg[0][0], wg[0][1], speed=P["speed_grasp"], tol=0.003, rot_tol=0.03, timeout=20)
        yield from robot.move_to(wg[1][0], wg[1][1], speed=P["speed_grasp"], tol=0.002, rot_tol=0.03, timeout=30)
        pm0, _ = mug()
        for _ in range(4):                                      # centre the wall between the fingers before closing
            pm, Rm = mug()
            pe, Re = ee_for_mug(pm, Rm, G)
            if np.linalg.norm(pe - robot.ee_pos()) < 0.0015:
                break
            robot.set_target(pe, Re)
            yield
        width = yield from robot.close_gripper()
        robot.note("grasp_width", round(float(width), 4))
        robot.note("grasp_mug_shift_mm", round(float(np.linalg.norm(mug()[0] - pm0)) * 1e3, 1))
        if not (P["grasp_width_min"] <= width <= P["grasp_width_max"]):
            robot.note("fail", "grasp_width")
            return "retry"

        # ---------------------------------------------------------------------------------------------------- lift
        robot.stage("lift")
        pm, Rm = mug()
        G = (Rm.T @ robot.ee_rot(), Rm.T @ (robot.ee_pos() - pm))    # measured grasp transform
        z0 = pm[2]
        lift_h = max(P["lift_height"], P["lift_z_min"] - robot.ee_pos()[2])
        p_lift = robot.ee_pos() + np.array([0.0, 0.0, lift_h])
        yield from robot.move_to(p_lift, robot.ee_rot(), speed=P["speed_carry"], tol=0.006, timeout=25,
                                 until=lambda: not held(G))
        track()
        if not held(G) or mug()[0][2] < z0 + 0.4 * P["lift_height"]:
            robot.note("fail", "lift")
            return "retry"
        pm, Rm = mug()
        G = (Rm.T @ robot.ee_rot(), Rm.T @ (robot.ee_pos() - pm))    # again, after the mug has settled in the fingers
        G_lift = G
        pk, Rk = rack()
        feas2, score2, cl2, m2, c2, why2 = choose_cluster(robot.joint_positions(), robot.ee_pos(), G, pk, Rk, P)
        robot.note("replan", dict(cluster=cl2, was=cl, feasible=feas2, margin=round(m2, 3), arm_clear=round(c2, 3), why=why2))
        cl = cl2

        # --------------------------------------------------------------------------------------------------- carry
        robot.stage("reorient")
        pk, Rk = rack()
        wps = place_waypoints(robot.ee_pos(), cl, G, pk, Rk, P)[:-3]   # reorient in place, [detour], carry
        for i, (pw, Rw) in enumerate(wps):
            if i == 1:
                robot.stage("carry")
            last = i == len(wps) - 1
            yield from robot.move_to(pw, Rw, speed=P["speed_carry"], rot_speed=P["rot_speed"],
                                     tol=0.006 if last else 0.03, rot_tol=0.05, timeout=70, until=lambda: not held(G))
            track()
            if not held(G):
                robot.note("fail", "carry")
                return "retry"
        pm, Rm = mug()
        Gn = (Rm.T @ robot.ee_rot(), Rm.T @ (robot.ee_pos() - pm))
        robot.note("slip_carry_mm", round(float(np.linalg.norm(Gn[1] - G_lift[1])) * 1e3, 1))
        robot.note("slip_carry_deg", round(float(np.degrees(rot_angle(Gn[0], G_lift[0]))), 1))
        G = Gn                                                   # held() from now on is relative to the current grip

        # ------------------------------------------------------------------------------- align, insert, seat (servo)
        tg = mug_targets(cl, P)
        rack0 = rack()[0]

        def target_fn(a_name, b_name):
            def f(s):
                pk_, Rk_ = rack()
                return to_base(tg[a_name] + s * (tg[b_name] - tg[a_name]), tg["R"], pk_, Rk_)
            return f

        robot.stage("align")
        reached, lost = yield from servo(target_fn("pre", "pre"), G, P["speed_align"], 0.0025, 0.04, 40)
        pt, Rt = target_fn("pre", "pre")(1.0)
        robot.note("align_err_mm", round(float(np.linalg.norm(pt - mug()[0])) * 1e3, 1))
        robot.note("align_err_deg", round(float(np.degrees(rot_angle(mug()[1], Rt))), 1))
        if lost:
            robot.note("fail", "align")
            return "retry"

        robot.stage("insert")
        reached, lost = yield from servo(target_fn("pre", "over"), G, P["speed_insert"], 0.003, 0.05, 60,
                                         path_len=float(np.linalg.norm(tg["over"] - tg["pre"])))
        robot.note("insert_reached", bool(reached))
        if lost:
            robot.note("fail", "insert")
            return "retry"

        robot.stage("seat")
        reached, lost = yield from servo(target_fn("over", "final"), G, P["speed_seat"], P["final_pos_tol"],
                                         P["final_rot_tol"], 40, path_len=float(np.linalg.norm(tg["final"] - tg["over"])))
        robot.note("seat_reached", bool(reached))
        if lost:
            robot.note("fail", "seat")
            return "retry"
        (pm, Rm), (pk, Rk) = mug(), rack()
        if P["final_touch"] and not assembled_error(pm, Rm, pk, Rk, [cl])[0]:
            robot.note("final_touch_used", True)
            reached, lost = yield from servo(target_fn("final", "medoid"), G, P["speed_seat"], 0.001, P["final_rot_tol"], 15,
                                             path_len=float(np.linalg.norm(tg["medoid"] - tg["final"])))
            if lost:
                robot.note("fail", "seat")
                return "retry"

        # ------------------------------------------------------------------------------------------ hold, release
        robot.stage("hold")
        pe, Re = robot.ee_pos(), robot.ee_rot()
        robot.set_target(pe, Re)
        yield from robot.wait(P["hold_steps"])
        (pm, Rm), (pk, Rk) = mug(), rack()
        ok, c2, dp, cos = assembled_error(pm, Rm, pk, Rk, [cl])
        robot.note("final_err_mm", [round(float(x) * 1e3, 1) for x in dp])
        robot.note("final_min_row_cos", round(cos, 3))
        robot.note("final_ok_while_held", bool(ok))
        robot.note("rack_moved_mm", round(float(np.linalg.norm(pk - rack0)) * 1e3, 1))
        if P["release"]:
            robot.stage("release")
            yield from release_and_back_off()
            robot.stage("retreat")
            yield from robot.wait(5)
        return "done"

    # ------------------------------------------------------------------------------------------------------ main loop
    result = "retry"
    k = 0
    while True:
        result = yield from attempt(k)
        if result == "nudged":
            continue
        if result != "retry" or robot.t > P["t_giveup"] or k + 1 >= max(1, int(P["max_attempts"])):
            break
        k += 1
        robot.stage("regrasp")                                   # open, pull the fingers out, go up, look again
        yield from release_and_back_off()
        yield from robot.move_to(robot.ee_pos() + np.array([0.0, 0.0, 0.08]), robot.ee_rot(), speed=P["speed_free"], timeout=20)
        yield from robot.wait(5)
    robot.note("attempts", k + 1)
    if result == "abort":
        return
    (pm, Rm), (pk, Rk) = mug(), rack()
    ok, cl, dp, cos = assembled_error(pm, Rm, pk, Rk)
    robot.note("end_err_mm", [round(float(x) * 1e3, 1) for x in dp])
    robot.note("end_min_row_cos", round(cos, 3))
    seen_ok = bool(robot.notes.get("final_ok_while_held", False))
    robot.stage("done_hung" if (ok or seen_ok) else ("done_not_hung" if result == "done" else "failed_" + str(robot.notes.get("fail", "grasp"))))
