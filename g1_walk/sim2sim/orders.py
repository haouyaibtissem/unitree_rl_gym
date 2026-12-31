"""Give the G1 typed orders. Put this file in g1-walk-sim2sim/sim2sim/ and run:
  python sim2sim/orders.py
"""
import threading
import time

import mujoco
import numpy as np

from run_g1_onnx import CTRL_DT, OnnxWalker, load_model, reset_robot

POLICY = "policies/g1_flat_200m.onnx"
SPEED = 0.7  # max arm joint speed, rad/s

# joint index: (shoulder pitch, shoulder roll, shoulder yaw, elbow)
LEFT, RIGHT = 15, 22
# pose = [pitch, roll, yaw, elbow]; roll is mirrored for the right arm
UP = [-2.0, 0.2, 0.0, 1.2]       # arm up (higher than this and it falls)
FRONT = [-1.4, 0.2, 0.0, 1.2]    # arm forward
SIDE = [0.0, 1.5, 0.0, 1.2]      # arm out to the side
WAVE = [-0.3, 1.3, 1.4, 0.0]     # hand up, ready to wave


class Walker(OnnxWalker):
  """Same policy, but it does not see the arms moved by an order. It was never
  trained with raised arms, and seeing them makes it lose its balance."""
  hidden = np.zeros(29, dtype=bool)

  def obs(self, model, data):
    o = super().obs(model, data)
    idx = np.flatnonzero(self.hidden)
    o[12 + idx] = 0.0       # joint positions (relative to default)
    o[12 + 29 + idx] = 0.0  # joint velocities
    return o


class Robot:
  def __init__(self, model):
    self.walker = Walker(model, POLICY)
    self.home = self.walker.default_q.copy()
    self.reset()

  def reset(self):
    self.goal = self.home.copy()
    self.now = self.home.copy()
    self.waving = False
    self.anchor = None  # spot the robot should stay on while it is not walking
    self.drift = np.zeros(2)
    self.still = 2.0  # seconds since the last walking command
    self.down = 2.0   # seconds since the arms came down
    self.walker.command[:] = 0
    self.walker.hidden = np.zeros(29, dtype=bool)

  def arm(self, side, pose):
    start = LEFT if side == "left" else RIGHT
    values = np.array(pose, dtype=float)
    if side == "right":
      values[1] *= -1
      values[2] *= -1
    self.goal[start:start + 4] = values

  def lower(self):
    self.goal = self.home.copy()
    self.waving = False

  def order(self, text):
    """Returns False if the order is unknown."""
    words = text.lower().split()
    if not words:
      return True
    sides = ["left", "right"]
    if any(w in words for w in ("lisra", "lissar", "left", "gauche")):
      sides = ["left"]
    if any(w in words for w in ("limna", "limin", "right", "droite")):
      sides = ["right"]
    verb = words[0]
    cmd = self.walker.command
    if verb in ("arfed", "leve", "raise"):
      self.waving = False
      pose = UP
      if "9oddam" in words or "front" in words:
        pose = FRONT
      if "jenb" in words or "side" in words:
        pose = SIDE
      cmd[:] = 0  # no walking with raised arms: it falls
      for s in sides:
        self.arm(s, pose)
    elif verb in ("habet", "baisse", "lower"):
      self.lower()
    elif verb in ("sellem", "salut", "wave"):
      cmd[:] = 0
      self.lower()
      self.arm("right", WAVE)
      self.waving = True
    elif verb in ("emchi", "marche", "walk"):
      self.lower()
      cmd[:] = [0.6, 0, 0]
    elif verb in ("arja3", "recule", "back"):
      self.lower()
      cmd[:] = [-0.2, 0, 0]
    elif verb in ("dour", "turn"):
      self.lower()
      cmd[:] = [0, 0, -0.6 if sides == ["right"] else 0.6]
    elif verb in ("7bes", "stop"):
      cmd[:] = 0
    else:
      return False
    return True

  def stay(self, data):
    """Velocity command that brings the robot back to its spot."""
    if self.anchor is None:
      self.anchor, self.drift = data.qpos[:2].copy(), np.zeros(2)
    w, x, y, z = data.qpos[3:7]
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    dx, dy = self.anchor - data.qpos[:2]
    err = np.array([np.cos(yaw) * dx + np.sin(yaw) * dy,
                    -np.sin(yaw) * dx + np.cos(yaw) * dy])
    self.drift = np.clip(self.drift + err * CTRL_DT, -3, 3)
    vx, vy = np.clip(2 * err + 0.5 * self.drift, [-1, -0.5], [1, 0.5])
    return np.array([vx, vy, 0.0])

  def step(self, model, data, t):
    wanted = self.walker.command.copy()
    arms_down = np.abs(self.now - self.home).max() < 0.05
    self.down = self.down + CTRL_DT if arms_down else 0.0
    if not self.waving and np.abs(self.goal - self.home).max() == 0:
      if self.down < 1.5:
        self.walker.command = np.zeros(3)  # arms down first, then walk
    walking = self.walker.command.any()
    if walking:
      self.anchor = None
    elif self.still >= 1.5:
      self.walker.command = self.stay(data)
    self.walker.control_step(model, data)  # the policy keeps the balance
    self.walker.command = wanted
    # lean back a little when the arms are in front, as a counterweight
    forward = -np.sin(np.clip(self.now[[LEFT, RIGHT]], -3, 0)).mean()
    data.ctrl[14] = self.home[14] - 0.35 * forward
    goal = self.goal.copy()
    if self.waving:
      goal[RIGHT + 3] += 0.6 * np.sin(2 * np.pi * 1.0 * t)
    self.still = 0.0 if self.walker.command.any() else self.still + CTRL_DT
    if self.still < 1.5:
      goal = self.home  # arms wait until the robot has stopped
    limit = SPEED * CTRL_DT * (4 if self.waving else 1)
    self.now += np.clip(goal - self.now, -limit, limit)
    # arms follow the orders, but only once an order moved them
    moved = np.abs(self.now - self.home) > 1e-3
    moved[:15] = False
    data.ctrl[moved] = self.now[moved]
    self.walker.hidden = moved
    mujoco.mj_step(model, data, nstep=self.walker.n_substeps)


HELP = """Orders:
  arfed yedik              both arms up
  arfed yed limna          right arm up   (lisra = left)
  arfed yedik 9oddam       arms forward
  arfed yedik jenb         arms to the sides
  habet yedik              arms down
  sellem                   wave
  emchi / arja3 / 7bes     walk / go back / stop
  dour limna / dour lisra  turn
  reset / quit
Walking lowers the arms first; raising the arms stops walking.
"""


def blue_scene(model):  # rose claire
  for i in range(model.ntex):
    a = model.tex_adr[i]
    n = model.tex_height[i] * model.tex_width[i]
    c = model.tex_nchannel[i]
    px = model.tex_data[a:a + n * c].reshape(n, c)
    k = px[:, :3].mean(axis=1, keepdims=True) / 255.0
    px[:, :3] = np.array([228, 160, 182]) + k * np.array([18, 50, 42])


def main():
  import mujoco.viewer

  model, data = load_model()
  blue_scene(model)
  robot = Robot(model)
  reset_robot(model, data, robot.walker)
  queue, stop = [], threading.Event()

  def read_orders():
    while not stop.is_set():
      try:
        queue.append(input("> ").strip())
      except EOFError:
        queue.append("quit")
        return

  print(HELP)
  threading.Thread(target=read_orders, daemon=True).start()
  with mujoco.viewer.launch_passive(model, data) as v:
    v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    v.cam.trackbodyid = model.body("pelvis").id
    v.cam.distance = 3.0
    t = 0.0
    while v.is_running():
      tick = time.perf_counter()
      with v.lock():
        while queue:
          text = queue.pop(0)
          if text == "quit":
            stop.set()
            break
          if text == "reset":
            reset_robot(model, data, robot.walker)
            robot.reset()
          elif not robot.order(text):
            print("ma fhemtch:", text)
        robot.step(model, data, t)
      if stop.is_set():
        break
      v.sync()
      t += CTRL_DT
      time.sleep(max(0.0, CTRL_DT - (time.perf_counter() - tick)))
  stop.set()
  time.sleep(0.5)  # let the viewer thread close before Python exits


if __name__ == "__main__":
  main()
