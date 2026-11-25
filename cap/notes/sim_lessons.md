# What the simulator runs have shown so far (shared notes for everyone writing cap/policies)

Measured on one_leg unless noted. Read before debugging a policy in the simulator.

- **Tracking lag.** The joints close about 40 % of the remaining pose error per control step. `Robot.move_to(speed=...)` now
  defaults to `lead = 3 x speed`, so free-space motion really moves at about `speed` per step (before, it was ~0.012 m/step
  whatever the speed). Wrist rotation: a lead of 0.6 rad gives ~0.21 rad/step.
- **Success thresholds.** In the simulator `sim_config.py` overrides `assembled_pos_threshold` to 5 mm on every axis
  (not 10/5/10). Rotation: every body axis cosine >= 0.94 (so the yaw about a screw axis must match too).
- **Never command a pose a joint cannot reach.** With a joint on its stop (seen: joint 6 at 3.753 when the gripper pitches
  forward more than ~35 deg from vertical at x 0.5-0.65; joint 7 at +-2.897) the diff-IK moves the other joints and the hand
  drifts or jerks by centimetres. Stop wrist turns ~0.12 rad before the joint-7 limit and then command the measured yaw.
  Joint 7 grows when the gripper yaw (down_rot) decreases; yaw 0 is about joint 7 = +0.8..1.3.
- **Fingers.** They open along the gripper y axis (confirmed). The two fingers are driven independently by effort, so a
  rigid part that is off-centre gets shoved by the first finger. A free part self-centres along the finger axis only: along
  the pad direction it can sit several mm off the TCP, so servo on the measured part pose, not on the TCP.
- **Opening can be slow** (2 mm per step when the pads are wedged). Wait until the measured width is really large before
  lifting; lifting early drags the part out.
- **Threads (square table leg).** Right-handed (gripper yaw decreasing tightens), about 9.5 mm per turn. The leg dropped
  into the pilot hole rests ~8.6 mm above the assembled depth, leaning ~4 deg. Closing a vertical gripper on it straightens
  it and can lever it up out of the pilot: after closing, servo the measured part back onto the hole axis and press down
  with a constant lead (command z = measured hand z - 8 mm, floored at the seated height) before and while turning. Do not
  make the hand follow the part upwards. At the bottom the leg keeps turning freely, so the yaw window can still be reached
  after it is seated.
- **Bracing by pushing** a part into the fixture corner with the closed gripper works to < 1 mm (push until the measured
  part position reaches the target computed from `obstacle_pos()`).
- **Debugging method that worked.** Run 16-32 envs with `--trace` on a few, bin failures by final stage and by the notes,
  then print the trace (ee, command, gripper width, part pose in the mating part's frame, joint 7) around the stage where
  one failing env diverges from a passing one. Fix the cause, rerun 128 envs with the same seed, then a new seed.
