"""one_leg (FurnitureBench): screw one leg into the square table top.

Plan
  1. Brace the table top: push it (closed gripper) forward against the front bar of the fixture, then sideways into the
     left corner, so that it cannot turn while the leg is screwed in.
  2. Grasp leg 4 where it lies, with the gripper tilted back by `tilt` so that after the leg is turned upright the gripper
     points forward and `tilt` below the horizontal.
  3. Lift, turn the leg upright (screw tip down), and servo the *measured* leg pose above the hole nearest the robot.
  4. Lower the leg into the hole, release, regrasp it from above.
  5. Screw: turn the wrist through its range, release, wind back, regrasp, until the leg sits at its assembled depth.
  6. Recovery: before every screw cycle check that the leg still stands in or near the hole. If it clearly does not
     (toppled, knocked away), pick it up again wherever it is (lying: pinch it from above, lay it down where and how it lay
     at the start, then as in 2; upright: from above) and insert it again. At most `max_attempts` insertions.

Changes against v1, each from a failure seen in traces of v1 (two scene banks, 14 failures of 256):
  * the first regrasp centres the fingers on the measured leg (which leans a few degrees in the pilot hole), not on the hole
    axis: with the hand 3-8 mm off, one finger arrived first and shoved the unthreaded leg out of the pilot hole (7 of 14).
  * once the leg is nearly down (thread engaged, < 4 mm to go) the hand no longer servoes the leg sideways and presses with
    a small lead only: the leg cannot move sideways any more, the correction wound up to its 1 cm limit and levered the
    table top out of its corner (5 of 14). A closed turn also stops when the table top moves.
  * a closed hand that holds nothing (width < 2 cm) opens and tries the grasp again instead of turning (1 of 14).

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
TIP_Y = -0.0563
J7_LIMIT = 2.897


def align_axis(a, b):
    """smallest rotation taking unit vector a to unit vector b."""
    v = np.cross(a, b)
    s, c = np.linalg.norm(v), float(np.dot(a, b))
    if s < 1e-9:
        return np.eye(3)
    return from_axis_angle(v / s * np.arctan2(s, c))


def policy(robot, tilt=1.0, push_z=0.02, push_speed=0.012, screw_dir=-1.0, grasp_up=0.012, press=0.008,
           rot_speed=0.6, insert_clear=0.045, corner="left", hole_pref="far", grasp_up_lying=0.003, stop_after=None,
           max_attempts=4, sabotage=None):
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
            R_des = align_axis(R_ref[0] @ a_ee, UP) @ R_ref[0]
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
        engaged = leg_rel()[1] - ASSEMBLED_Y < 0.004     # thread engaged: the leg can no longer be moved sideways
        if not engaged:
            xy_cmd[0] = xy_cmd[0] + 0.5 * (ax - lp[:2])
            off = xy_cmd[0] - ax
            n = np.linalg.norm(off)
            if n > 0.01:
                xy_cmd[0] = ax + off / n * 0.01
        z_floor = hole_world(hx, hz, ASSEMBLED_Y)[2] + (ep[2] - lp[2]) - 0.003
        return xy_cmd[0], max(ep[2] - (0.003 if engaged else press), z_floor)

    def turn(direction, closed, z_ref, max_steps=45):
        """turn the wrist about the hole axis until joint 7 nears its limit (never command a yaw the wrist cannot reach:
        with joint 7 on its stop the IK moves the other joints and the hand jerks sideways).
        closed: the leg is in the fingers; press down, never follow the leg upwards. Returns the angle turned."""
        turned = 0.0
        j_prev = robot.joint_positions()[6]
        top0 = top_pose()
        for k in range(max_steps):
            if closed and (np.linalg.norm(robot.part_pos(TOP) - top0[0]) > 0.002 or rot_angle(robot.part_rot(TOP), top0[1]) > 0.035):
                robot.note("top_moved_t", robot.t)
                break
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


    R_ref = [None]        # gripper orientation that holds the leg upright (set at every grasp)
    above = ASSEMBLED_Y + insert_clear

    def leg_up():
        """cosine between the leg axis and the table-top normal."""
        return float(robot.part_rot(LEG)[:, 1] @ robot.part_rot(TOP)[:, 1])

    def in_hole(lat=0.008, depth=0.016):
        """the screw tip is in the hole (the leg may lean: look at its tip, not at its origin)."""
        p, R = top_pose()
        tip = R.T @ (robot.part_pos(LEG) + robot.part_rot(LEG) @ np.array([0.0, TIP_Y, 0.0]) - p)
        return np.hypot(tip[0] - hx, tip[2] - hz) < lat and tip[1] - (ASSEMBLED_Y + TIP_Y) < depth and leg_up() > 0.8

    def yaw_centre():
        """wrist yaw at which joint 7 is in the middle of its range (joint 7 grows when the yaw decreases)."""
        eR = robot.ee_rot()
        return float(np.arctan2(eR[1, 0], eR[0, 0]) + robot.joint_positions()[6])

    def lost():
        """the leg clearly is not standing in / at the hole any more."""
        p, R = top_pose()
        tip = R.T @ (robot.part_pos(LEG) + robot.part_rot(LEG) @ np.array([0.0, TIP_Y, 0.0]) - p)
        return leg_up() < 0.6 or np.hypot(tip[0] - hx, tip[2] - hz) > 0.02 or tip[1] - (ASSEMBLED_Y + TIP_Y) > 0.03

    def face_yaw(near):
        """wrist yaw closest to `near` at which the fingers close on two flat faces of the (square) leg."""
        lx = robot.part_rot(LEG)[:, 0]
        return near + wrap((np.arctan2(lx[1], lx[0]) - near) * 4) / 4

    # ------------------------------------------------------------------ 2. pick the leg up, wherever it is
    def grasp_rot():
        a = robot.part_rot(LEG)[:, 1]
        a = a - a[2] * UP
        a /= np.linalg.norm(a)
        z_ee = -np.cos(tilt) * UP - np.sin(tilt) * a
        y_ee = np.cross(a, UP)
        x_ee = np.cross(y_ee, z_ee)
        return np.stack([x_ee, y_ee, z_ee], 1)

    stage_pos = robot.part_pos(LEG)                  # where the leg lay at the start: free table, reachable
    a_nom = robot.part_rot(LEG)[:, 1].copy()         # ... and the direction it pointed in (the tilted grasp works for it)
    a_nom[2] = 0.0
    a_nom /= np.linalg.norm(a_nom)
    robot.note("leg_dir0_deg", float(np.degrees(np.arctan2(a_nom[1], a_nom[0]))))

    def lay_down():
        """a leg that fell over somewhere, pointing anywhere: pinch it from straight above, carry it back to where it lay
        at the start and lay it down pointing the way it did then (the tilted grasp of step 2 needs that direction: tilted
        the other way the wrist cannot turn the leg upright). Returns True if the leg lies there afterwards."""
        robot.stage("leg_lay_approach")
        lp, lR = robot.part_pose(LEG)
        a = lR[:, 1] - lR[2, 1] * UP
        a /= np.linalg.norm(a)
        d = wrap(np.arctan2(a_nom[1], a_nom[0]) - np.arctan2(a[1], a[0]))      # turn about the vertical that is needed
        best = None
        c = yaw_centre()
        for sgn in (1.0, -1.0):                      # the two ways of putting the fingers across the leg
            y_ee = sgn * np.cross(a, UP)
            Rg = np.stack([np.cross(y_ee, -UP), y_ee, -UP], 1)
            yaw = c + wrap(np.arctan2(Rg[1, 0], Rg[0, 0]) - c)
            cost = max(abs(yaw - c), abs(yaw + d - c))   # keep joint 7 away from its stops before and after the turn
            if best is None or cost < best[0]:
                best = (cost, Rg, yaw)
        Rg = best[1]
        room = J7_LIMIT - 0.25
        d = float(np.clip(best[2] + d, c - room, c + room) - best[2])   # as far as the wrist goes; the rest next time
        yield from robot.move_to([lp[0], lp[1], lp[2] + 0.09], Rg, speed=0.04, rot_speed=0.3, timeout=50, tol=0.008, rot_tol=0.08)
        robot.stage("leg_lay_grasp")
        lp = robot.part_pos(LEG)
        yield from robot.move_to([lp[0], lp[1], lp[2] + 0.002], Rg, speed=0.02, timeout=40, tol=0.003)
        z0 = robot.part_pos(LEG)[2]
        yield from robot.close_gripper()
        yield from robot.move_rel([0, 0, 0.08], speed=0.025, timeout=30)
        if robot.part_pos(LEG)[2] < z0 + 0.03:
            yield from robot.open_gripper()
            yield from robot.move_rel([0, 0, 0.05], speed=0.03, timeout=10)
            return False
        robot.stage("leg_lay_carry")
        Rt = rot_z(d) @ Rg
        off = robot.ee_pos() - robot.part_pos(LEG)
        yield from robot.move_to([stage_pos[0] + off[0], stage_pos[1] + off[1], robot.ee_pos()[2]], Rt, speed=0.04, rot_speed=0.25, timeout=50, tol=0.008, rot_tol=0.08)
        robot.stage("leg_lay_place")
        for _ in range(40):
            lp, ep = robot.part_pos(LEG), robot.ee_pos()
            if lp[2] < 0.019:
                break
            robot.step_toward([ep[0] + stage_pos[0] - lp[0], ep[1] + stage_pos[1] - lp[1], ep[2] - 0.02], Rt, speed=0.012)
            yield
        yield from robot.open_gripper(width=0.055, timeout=40)
        yield from robot.move_rel([0, 0, 0.08], speed=0.03, timeout=15)
        yield from robot.wait(3)
        return True

    def acquire():
        """grasp and lift the leg. Returns "side" (lying leg, tilted grasp), "top" (upright leg, grasp from above) or None."""
        yield from robot.open_gripper(width=0.055, timeout=40)
        ep = robot.ee_pos()
        if ep[2] < 0.12:
            yield from robot.move_to([ep[0], ep[1], 0.14], speed=0.03, timeout=20)
        for attempt in range(3):
            lp, lR = robot.part_pose(LEG)
            robot.note("leg_state_t%d" % robot.t, [float(x) for x in lp] + [float(x) for x in lR[:, 1]])
            if lp[2] < -0.02:                        # fell off the table
                return "lost"
            upright = lR[2, 1] > 0.6
            if not upright:
                a = lR[:, 1] - lR[2, 1] * UP
                a /= max(np.linalg.norm(a), 1e-9)
                if abs(lR[2, 1]) > 0.25 or float(a @ a_nom) < 0.8 or lp[2] > 0.03:
                    ok = yield from lay_down()
                    if not ok:
                        continue
            lp = robot.part_pos(LEG)
            if upright:
                robot.stage("leg_top_approach")
                Rg = down_rot(face_yaw(yaw_centre()))
                yield from robot.move_to([lp[0], lp[1], lp[2] + grasp_up + 0.06], Rg, speed=0.035, rot_speed=0.3, timeout=60)
                robot.stage("leg_top_grasp")
                lp = robot.part_pos(LEG)
                yield from robot.move_to([lp[0], lp[1], lp[2] + grasp_up], Rg, speed=0.02, timeout=25, tol=0.003)
            else:
                robot.stage("leg_approach")
                Rg = grasp_rot()
                pre = lp - Rg[:, 2] * 0.07
                yield from robot.move_to(pre, Rg, speed=0.035, rot_speed=0.2, timeout=70)
                robot.stage("leg_grasp")
                lp = robot.part_pos(LEG)
                yield from robot.move_to([lp[0], lp[1], lp[2] + grasp_up_lying], Rg, speed=0.02, timeout=40, tol=0.003)
            z0 = robot.part_pos(LEG)[2]
            yield from robot.close_gripper()
            robot.stage("leg_lift")
            yield from robot.move_rel([0, 0, 0.10 if not upright else 0.05], speed=0.025, timeout=30)
            if robot.part_pos(LEG)[2] > z0 + 0.03 and robot.gripper_width() > 0.02:
                R_ref[0] = align_axis(robot.part_rot(LEG)[:, 1], UP) @ robot.ee_rot()
                return "top" if upright else "side"
            robot.stage("leg_regrasp")
            yield from robot.open_gripper()
            yield from robot.move_rel([0, 0, 0.05], speed=0.03, timeout=10)
        return None

    # ------------------------------------------------------------------ 3./4. upright above the hole, insert
    def insert_held():
        yield from servo_leg(above + 0.04, "leg_upright", tol=0.01, ang_tol=0.1, timeout=80, speed=0.03, settle=1)
        yield from servo_leg(above, "leg_above_hole", tol=0.002, ang_tol=0.03, timeout=60, speed=0.015)
        robot.stage("insert")
        last_y, still = None, 0
        for _ in range(60):
            lp, lR = robot.part_pose(LEG)
            lr = leg_rel()
            goal = hole_world(hx, hz, lr[1] - 0.006)
            ep, eR = robot.ee_pos(), robot.ee_rot()
            R_des = align_axis(R_ref[0] @ (eR.T @ lR[:, 1]), UP) @ R_ref[0]
            Q = R_des @ eR.T
            robot.step_toward(goal + Q @ (ep - lp), R_des, speed=0.006, rot_speed=0.1, lead=0.012)
            yield
            y = leg_rel()[1]
            still = still + 1 if last_y is not None and last_y - y < 0.0004 else 0
            last_y = y
            if still >= 5 or y < ASSEMBLED_Y + 0.004:
                break
        lr = leg_rel()
        robot.note("insert_depth", float(lr[1] - ASSEMBLED_Y))
        robot.note("insert_xz_err", [lr[0] - hx, lr[2] - hz])

    def release_and_back():
        yield from robot.open_gripper(width=0.055, timeout=40)
        back = robot.ee_pos() - robot.ee_rot()[:, 2] * 0.06
        yield from robot.move_to(back, speed=0.03, timeout=20)

    # ------------------------------------------------------------------ 5. screw
    def screw(holding):
        """screw cycles. Returns True when assembled, False when the leg is no longer in the hole or does not go down
        (the caller then picks it up and inserts it again). holding: the leg is already in a top grasp."""
        total = 0.0
        if not holding:
            robot.stage("screw_approach")
            lp = robot.part_pos(LEG)
            xy = axis_xy()
            yaw0 = np.arctan2(robot.ee_rot()[1, 0], robot.ee_rot()[0, 0])
            yield from robot.move_to([xy[0], xy[1], lp[2] + grasp_up + 0.07], down_rot(yaw0), speed=0.03, rot_speed=0.2, timeout=50)
        for cycle in range(12):
            if not (holding and cycle == 0):
                if lost():
                    robot.note("lost_cycle", cycle)
                    return False
                robot.stage("screw_wind")
                yield from turn(-screw_dir, False, robot.part_pos(LEG)[2])
                robot.stage("screw_grasp")
                # the leg has a square cross-section: close the fingers on two flat faces, not across a diagonal (on a
                # diagonal the pads slide off the edges and shove a leg that is already seated out of the table top). Turn
                # the wrist the short way in the screwing direction (away from the joint-7 stop) to a face normal.
                lx = robot.part_rot(LEG)[:, 0]
                eR = robot.ee_rot()
                yaw = np.arctan2(eR[1, 0], eR[0, 0])
                delta = (screw_dir * (np.arctan2(lx[1], lx[0]) - yaw)) % (np.pi / 2)
                Rg = down_rot(yaw + screw_dir * delta)
                # centre the fingers on the leg where they will touch it (it leans in the pilot hole), not on the hole axis:
                # a finger that arrives first shoves the unthreaded leg out of the hole
                gp = lambda h=0.0: robot.part_pos(LEG) + robot.part_rot(LEG)[:, 1] * grasp_up + UP * h
                yield from robot.move_to(gp(0.03), Rg, speed=0.02, rot_speed=0.3, timeout=10, rot_tol=0.03)
                yield from robot.move_to(gp(), Rg, speed=0.02, timeout=12, tol=0.003, rot_tol=0.05)
                for _ in range(6):
                    g = gp()
                    if np.linalg.norm(g[:2] - robot.ee_pos()[:2]) < 0.001:
                        break
                    robot.set_target(g, Rg)
                    yield
                yield from robot.close_gripper(timeout=8)
            # closing the fingers straightens the leaning leg and can lever it out of the pilot hole: put it back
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
            if robot.gripper_width() < 0.02 or lost():       # nothing in the hand: do not turn
                robot.note("empty_grasp", cycle)
                yield from robot.open_gripper(width=0.055, timeout=40)
                yield from robot.move_rel([0, 0, 0.04], speed=0.03, timeout=8)
                if lost():
                    robot.note("lost_seat", cycle)
                    return False
                continue
            robot.stage("screw_turn")
            total += (yield from turn(screw_dir, True, robot.part_pos(LEG)[2]))
            robot.note("depth_cycle_%d" % cycle, float(leg_rel()[1] - ASSEMBLED_Y))
            robot.note("yaw_cycle_%d" % cycle, rel_yaw())
            if assembled():
                robot.stage("screw_done")
                yield from robot.wait(3)
                robot.note("turned", total)
                return True
            # do not lift before the fingers have really let go (they sometimes open slowly; lifting then drags the leg out)
            yield from robot.open_gripper(width=0.055, timeout=40)
            yield from robot.move_rel([0, 0, 0.03], speed=0.03, timeout=6)
        return False

    done = False
    for attempt in range(max_attempts):
        robot.note("attempts", attempt + 1)
        kind = yield from acquire()
        if kind == "lost":
            break
        if kind is None:
            robot.stage("leg_grasp_failed")
            continue
        if attempt == 0:
            robot.note("grasp_width", robot.gripper_width())
        yield from insert_held()
        if sabotage == "drop" and attempt == 0:        # test hook: let the leg fall over next to the hole
            yield from robot.move_rel([0.0, -0.03, 0.05], speed=0.03, timeout=20)
        if sabotage == "pull" and attempt == 0:        # test hook: leave the leg standing on the table top, off the hole
            yield from robot.move_rel([0, 0, 0.03], speed=0.02, timeout=10)
            yield from robot.move_rel([-0.03, 0, 0], speed=0.02, timeout=10)
            yield from robot.move_rel([0, 0, -0.012], speed=0.01, timeout=10)
        holding = kind == "top" and sabotage is None
        if not holding:
            yield from release_and_back()
        done = yield from screw(holding)
        if done:
            break
        robot.stage("recover")
    yield from robot.open_gripper()
    yield from robot.move_rel([0, 0, 0.08], speed=0.03, timeout=20)
    robot.stage("finished" if done else "gave_up")
