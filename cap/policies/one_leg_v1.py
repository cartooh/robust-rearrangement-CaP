"""one_leg (FurnitureBench): screw one leg into the square table top.

Plan
  1. Brace the table top: push it (closed gripper) forward against the front bar of the fixture, then sideways into the
     left corner, so that it cannot turn while the leg is screwed in.
  2. Grasp leg 4 where it lies, with the gripper tilted back by `tilt` so that after the leg is turned upright the gripper
     points forward and `tilt` below the horizontal.
  3. Lift, turn the leg upright (screw tip down), and servo the *measured* leg pose above the hole nearest the robot.
  4. Lower the leg into the hole, release, regrasp it from above.
  5. Screw: turn the wrist through its range, release, wind back, regrasp, until the leg sits at its assembled depth.

Geometry (part-local frames, from the meshes and furniture/square_table.py)
  table top: 0.1625 square, 0.03125 thick, local y = up. Holes at local (x, z) = (+-0.05625, +-0.05625).
  leg: local y = long axis; screw tip at y = -0.0563, head end at y = +0.0312, radius 0.015.
  assembled: leg origin at table-top local (hx, 0.046875, hz), same orientation as the table top.
"""
import numpy as np
from cap.runtime import rot_z, axis_angle, from_axis_angle, rot_angle, down_rot, wrap

UP = np.array([0.0, 0.0, 1.0])
TOP, LEG = "square_table_top", "square_table_leg4"
TOP_HALF = 0.08125
HOLE = 0.05625
ASSEMBLED_Y = 0.046875
J7_LIMIT = 2.897


def align_axis(a, b):
    """smallest rotation taking unit vector a to unit vector b."""
    v = np.cross(a, b)
    s, c = np.linalg.norm(v), float(np.dot(a, b))
    if s < 1e-9:
        return np.eye(3)
    return from_axis_angle(v / s * np.arctan2(s, c))


def policy(robot, tilt=1.0, push_z=0.02, push_speed=0.012, screw_dir=-1.0, grasp_up=0.012, press=0.008,
           rot_speed=0.6, insert_clear=0.045, corner="left", hole_pref="far", grasp_z=0.018, stop_after=None):
    side = 1.0 if corner == "left" else -1.0

    def top_pose():
        return robot.part_pose(TOP)

    def hole_world(hx, hz, y):
        p, R = top_pose()
        return p + R @ np.array([hx, y, hz])

    def leg_rel():
        """leg origin in the table-top frame."""
        p, R = top_pose()
        return R.T @ (robot.part_pos(LEG) - p)

    # ------------------------------------------------------------------ 1. brace the table top in the corner
    f = robot.obstacle_pos()
    target_x = f[0] - 0.01 - TOP_HALF
    target_y = f[1] + side * (0.165 - TOP_HALF)
    robot.note("corner_target", [target_x, target_y])

    def push(axis, sign, target, name):
        """push the table top along base axis `axis` (0 = x, 1 = y) in direction `sign` until its centre reaches `target`."""
        robot.stage(name)
        p = robot.part_pos(TOP)
        if sign * (target - p[axis]) < 0.002:
            return
        start = p.copy()
        start[axis] -= sign * (TOP_HALF + 0.035)
        R = down_rot(0.0)
        yield from robot.open_gripper(timeout=1)
        robot.set_gripper(True)
        yield from robot.move_to([start[0], start[1], 0.09], R, speed=0.03, timeout=60)
        yield from robot.move_to([start[0], start[1], push_z], R, speed=0.03, timeout=30)
        goal = start.copy()
        goal[axis] = target - sign * 0.06      # the fingers cannot go further than this even if the part slips aside
        goal[2] = push_z
        yield from robot.move_to(goal, R, speed=push_speed, timeout=90, lead=0.02,
                                 until=lambda: sign * (target - robot.part_pos(TOP)[axis]) < 0.001)
        back = robot.ee_pos()
        back[axis] -= sign * 0.02
        yield from robot.move_to(back, R, speed=0.03, timeout=10)
        yield from robot.move_to([back[0], back[1], 0.09], R, speed=0.03, timeout=30)

    yield from push(0, 1.0, target_x, "push_x")
    yield from push(1, side, target_y, "push_y")
    p = robot.part_pos(TOP)
    if abs(p[0] - target_x) > 0.004:
        yield from push(0, 1.0, target_x, "push_x2")
    p, R = top_pose()
    robot.note("top_after_push", [p[0] - target_x, p[1] - target_y, float(np.degrees(np.arctan2(R[1, 2], R[0, 2])))])
    if stop_after == "push":
        return

    # ------------------------------------------------------------------ 2. grasp the lying leg
    robot.stage("leg_approach")
    yield from robot.open_gripper(timeout=1)

    def grasp_rot():
        a = robot.part_rot(LEG)[:, 1]
        a = a - a[2] * UP
        a /= np.linalg.norm(a)
        z_ee = -np.cos(tilt) * UP - np.sin(tilt) * a
        y_ee = np.cross(a, UP)
        x_ee = np.cross(y_ee, z_ee)
        return np.stack([x_ee, y_ee, z_ee], 1)

    for attempt in range(3):
        Rg = grasp_rot()
        lp = robot.part_pos(LEG)
        pre = lp - Rg[:, 2] * 0.07
        yield from robot.move_to(pre, Rg, speed=0.035, rot_speed=0.2, timeout=70)
        robot.stage("leg_grasp")
        lp = robot.part_pos(LEG)
        yield from robot.move_to([lp[0], lp[1], grasp_z], Rg, speed=0.02, timeout=40, tol=0.003)
        w = yield from robot.close_gripper()
        robot.stage("leg_lift")
        yield from robot.move_rel([0, 0, 0.10], speed=0.025, timeout=30)
        if robot.part_pos(LEG)[2] > 0.06 and robot.gripper_width() > 0.02:
            break
        robot.stage("leg_regrasp")
        yield from robot.open_gripper()
    else:
        robot.stage("leg_grasp_failed")
        return
    robot.note("grasp_width", robot.gripper_width())
    a0 = robot.part_rot(LEG)[:, 1]
    R_ref = align_axis(a0, UP) @ robot.ee_rot()      # gripper orientation that holds the leg upright
    if stop_after == "grasp":
        return

    # ------------------------------------------------------------------ 3. upright + above the hole (servo on the leg pose)
    # hole nearest to the robot and away from the side wall
    cands = [(hx, hz) for hx in (-HOLE, HOLE) for hz in (-HOLE, HOLE)]
    xs = -1.0 if hole_pref == "far" else 1.0
    hx, hz = min(cands, key=lambda c: xs * hole_world(c[0], c[1], 0.0)[0] + side * 0.5 * hole_world(c[0], c[1], 0.0)[1])
    robot.note("hole", [hx, hz])

    def servo_leg(height, name, tol=0.003, ang_tol=0.04, timeout=90, speed=0.02, gain=1.0, settle=2):
        """bring the leg upright with its origin above the hole at table-top local height `height`."""
        robot.stage(name)
        ok = 0
        for _ in range(timeout):
            lp, lR = robot.part_pose(LEG)
            goal = hole_world(hx, hz, height)
            ep, eR = robot.ee_pos(), robot.ee_rot()
            a_ee = eR.T @ lR[:, 1]                       # leg axis in the gripper frame (changes only if the leg slips)
            R_des = align_axis(R_ref @ a_ee, UP) @ R_ref
            Q = R_des @ eR.T
            p_des = goal + Q @ (ep - lp)
            err, ang = np.linalg.norm(goal - lp), np.arccos(np.clip(lR[2, 1], -1, 1))
            if err < tol and ang < ang_tol:
                ok += 1
                if ok >= settle:
                    return True
            else:
                ok = 0
            robot.step_toward(ep + gain * (p_des - ep), R_des, speed=speed, rot_speed=0.2)
            yield
        return False

    above = ASSEMBLED_Y + insert_clear
    yield from servo_leg(above + 0.04, "leg_upright", tol=0.01, ang_tol=0.1, timeout=80, speed=0.03, settle=1)
    yield from servo_leg(above, "leg_above_hole", tol=0.002, ang_tol=0.03, timeout=60, speed=0.015)
    robot.note("j6_above", float(robot.joint_positions()[5]))
    lr = leg_rel()
    robot.note("above_hole_err", [lr[0] - hx, lr[2] - hz, float(np.degrees(np.arccos(np.clip(robot.part_rot(LEG)[2, 1], -1, 1))))])
    if stop_after == "above":
        return

    # ------------------------------------------------------------------ 4. insert
    robot.stage("insert")
    last_y, still = None, 0
    for _ in range(60):
        lp, lR = robot.part_pose(LEG)
        lr = leg_rel()
        goal = hole_world(hx, hz, lr[1] - 0.006)
        ep, eR = robot.ee_pos(), robot.ee_rot()
        R_des = align_axis(R_ref @ (eR.T @ lR[:, 1]), UP) @ R_ref
        Q = R_des @ eR.T
        robot.step_toward(goal + Q @ (ep - lp), R_des, speed=0.006, rot_speed=0.1, lead=0.012)
        yield
        y = leg_rel()[1]
        still = still + 1 if last_y is not None and last_y - y < 0.0004 else 0
        last_y = y
        if still >= 5 or y < ASSEMBLED_Y + 0.004:
            break
    robot.note("insert_depth", float(leg_rel()[1] - ASSEMBLED_Y))
    lr = leg_rel()
    robot.note("insert_xz_err", [lr[0] - hx, lr[2] - hz])
    yield from robot.open_gripper()
    ep = robot.ee_pos()
    back = ep - robot.ee_rot()[:, 2] * 0.06
    yield from robot.move_to(back, speed=0.03, timeout=20)
    if stop_after == "insert":
        return

    # ------------------------------------------------------------------ 5. screw
    def seated():
        r = leg_rel()
        return abs(r[1] - ASSEMBLED_Y) < 0.004 and abs(r[0] - hx) < 0.004 and abs(r[2] - hz) < 0.004

    def rel_yaw():
        """yaw of the leg about its axis relative to the table top (the assembled pose has the same orientation)."""
        Rr = robot.part_rot(TOP).T @ robot.part_rot(LEG)
        return float(np.arctan2(Rr[0, 2], Rr[0, 0]))

    def assembled():
        Rr = robot.part_rot(TOP).T @ robot.part_rot(LEG)
        return seated() and min(Rr[0, 0], Rr[1, 1], Rr[2, 2]) > 0.96

    def axis_xy():
        """the hole axis in the base frame (xy), from the table-top pose."""
        return hole_world(hx, hz, ASSEMBLED_Y)[:2]

    xy_cmd = [None]

    def held_target():
        """command for the hand while it holds the upright leg over the hole: servo the *measured* leg onto the hole axis
        (the leg sits a few mm off-centre between the pads) and press down by a fixed lead, down to the seated height."""
        ax = axis_xy()
        lp, ep = robot.part_pos(LEG), robot.ee_pos()
        if xy_cmd[0] is None:
            xy_cmd[0] = ep[:2].copy()
        xy_cmd[0] = xy_cmd[0] + 0.5 * (ax - lp[:2])
        off = xy_cmd[0] - ax
        n = np.linalg.norm(off)
        if n > 0.01:
            xy_cmd[0] = ax + off / n * 0.01
        z_floor = hole_world(hx, hz, ASSEMBLED_Y)[2] + (ep[2] - lp[2]) - 0.003
        return xy_cmd[0], max(ep[2] - press, z_floor)

    def turn(direction, closed, z_ref, max_steps=45):
        """turn the wrist about the hole axis until joint 7 nears its limit (never command a yaw the wrist cannot reach:
        with joint 7 on its stop the IK moves the other joints and the hand jerks sideways).
        closed: the leg is in the fingers; press down, never follow the leg upwards. Returns the angle turned."""
        turned = 0.0
        j_prev = robot.joint_positions()[6]
        for k in range(max_steps):
            eR = robot.ee_rot()
            yaw = np.arctan2(eR[1, 0], eR[0, 0])
            j = robot.joint_positions()[6]
            # joint 7 grows when the yaw decreases
            room = (J7_LIMIT - 0.12) - (j if direction < 0 else -j)
            if room < 0.05 or (closed and assembled()):
                break
            step = min(rot_speed * (0.4 if closed and seated() else 1.0), room)
            xy, z = held_target() if closed else (axis_xy(), z_ref + grasp_up + 0.03)
            robot.set_target([xy[0], xy[1], z], down_rot(yaw + direction * step))
            yield
            turned += abs(robot.joint_positions()[6] - j_prev)
            j_prev = robot.joint_positions()[6]
        eR = robot.ee_rot()
        robot.set_target(robot.cmd_pos, down_rot(np.arctan2(eR[1, 0], eR[0, 0])))
        return turned

    robot.stage("screw_approach")
    lp = robot.part_pos(LEG)
    xy = axis_xy()
    yaw0 = np.arctan2(robot.ee_rot()[1, 0], robot.ee_rot()[0, 0])
    yield from robot.move_to([xy[0], xy[1], lp[2] + grasp_up + 0.07], down_rot(yaw0), speed=0.03, rot_speed=0.2, timeout=50)
    total = 0.0
    for cycle in range(12):
        robot.stage("screw_wind")
        yield from turn(-screw_dir, False, robot.part_pos(LEG)[2])
        robot.stage("screw_grasp")
        # the leg has a square cross-section: close the fingers on two flat faces, not across a diagonal (on a diagonal the
        # pads slide off the edges and shove a leg that is already seated out of the table top). Turn the wrist the short
        # way in the screwing direction (away from the joint-7 stop) until the finger axis is along a face normal.
        lx = robot.part_rot(LEG)[:, 0]
        eR = robot.ee_rot()
        yaw = np.arctan2(eR[1, 0], eR[0, 0])
        delta = (screw_dir * (np.arctan2(lx[1], lx[0]) - yaw)) % (np.pi / 2)
        Rg = down_rot(yaw + screw_dir * delta)
        lp = robot.part_pos(LEG)
        xy = axis_xy()
        yield from robot.move_to([xy[0], xy[1], lp[2] + grasp_up + 0.03], Rg, speed=0.02, rot_speed=0.3, timeout=10, rot_tol=0.03)
        yield from robot.move_to([xy[0], xy[1], lp[2] + grasp_up], Rg, speed=0.02, timeout=12, tol=0.003, rot_tol=0.05)
        yield from robot.close_gripper(timeout=8)
        # closing the fingers straightens the leaning leg and can lever it out of the pilot hole: put it back before turning
        robot.stage("screw_seat")
        xy_cmd[0] = None
        d_before = leg_rel()[1] - ASSEMBLED_Y
        for _ in range(15):
            xy, z = held_target()
            robot.set_target([xy[0], xy[1], z])
            yield
            r = leg_rel()
            if np.hypot(r[0] - hx, r[2] - hz) < 0.0015 and r[1] - ASSEMBLED_Y < 0.0105:
                break
        robot.note("seat_%d" % cycle, [float(d_before), float(leg_rel()[1] - ASSEMBLED_Y)])
        robot.stage("screw_turn")
        total += (yield from turn(screw_dir, True, robot.part_pos(LEG)[2]))
        robot.note("depth_cycle_%d" % cycle, float(leg_rel()[1] - ASSEMBLED_Y))
        robot.note("yaw_cycle_%d" % cycle, rel_yaw())
        if assembled():
            robot.stage("screw_done")
            yield from robot.wait(3)
            break
        # do not lift before the fingers have really let go (they sometimes open slowly; lifting then drags the leg out)
        yield from robot.open_gripper(width=0.055, timeout=40)
        yield from robot.move_rel([0, 0, 0.03], speed=0.03, timeout=6)
    robot.note("turned", total)
    yield from robot.open_gripper()
    yield from robot.move_rel([0, 0, 0.08], speed=0.03, timeout=20)
    robot.stage("finished")
