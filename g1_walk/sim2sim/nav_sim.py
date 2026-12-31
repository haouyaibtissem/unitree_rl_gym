"""G1 + walking policy + simulated lidar, controlled over UDP.
Runs in the .venv (Python 3.12). Put it in g1-walk-sim2sim/sim2sim/.
  python sim2sim/nav_sim.py            (add --headless for no window)
"""
import json
import socket
import sys
import time

import mujoco
import numpy as np
from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.g1 import g1_constants
from mujoco_playground._src.locomotion.g1.base import get_assets

from run_g1_onnx import CTRL_DT, SIM_DT, OnnxWalker, reset_robot

POLICY = "policies/g1_flat_200m.onnx"
LISTEN = ("127.0.0.1", 5005)  # velocity commands come in here
SEND = ("127.0.0.1", 5006)    # robot state and lidar go out here
BEAMS, MAX_RANGE, LIDAR_HEIGHT = 360, 8.0, 0.5
# obstacles: x, y, half size x, half size y
BOXES = [(2.0, 0.0, 0.25, 0.25), (3.5, 1.5, 0.2, 0.6), (3.5, -1.5, 0.6, 0.2)]


def load_model():
  mjx_env.ensure_menagerie_exists()
  spec = mujoco.MjSpec.from_file(
      g1_constants.FEET_ONLY_FLAT_TERRAIN_XML.as_posix(), assets=get_assets())
  for x, y, sx, sy in BOXES:
    spec.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX, pos=[x, y, 0.5], size=[sx, sy, 0.5],
        rgba=[0.8, 0.3, 0.2, 1], group=4, contype=0, conaffinity=0)
  model = spec.compile()
  model.opt.timestep = SIM_DT
  model.vis.global_.offwidth, model.vis.global_.offheight = 640, 480
  return model, mujoco.MjData(model)


def pose(data):
  w, x, y, z = data.qpos[3:7]
  yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
  return float(data.qpos[0]), float(data.qpos[1]), float(yaw)


def lidar(model, data):
  x, y, yaw = pose(data)
  start = np.array([x, y, LIDAR_HEIGHT])
  only_boxes = np.array([0, 0, 0, 0, 1, 0], dtype=np.uint8)  # geom group 4
  hit = np.zeros(1, dtype=np.int32)
  ranges = []
  for a in yaw + np.linspace(-np.pi, np.pi, BEAMS, endpoint=False):
    d = mujoco.mj_ray(model, data, start, np.array([np.cos(a), np.sin(a), 0.0]),
                      only_boxes, 1, -1, hit)
    ranges.append(round(float(d), 3) if 0 <= d <= MAX_RANGE else None)
  return ranges


def main():
  headless = "--headless" in sys.argv
  model, data = load_model()
  walker = OnnxWalker(model, POLICY)
  reset_robot(model, data, walker)
  sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
  sock.bind(LISTEN)
  sock.setblocking(False)
  viewer = None
  if not headless:
    from mujoco import viewer as mj_viewer
    viewer = mj_viewer.launch_passive(model, data)
    viewer.cam.distance = 8.0
    viewer.cam.elevation = -60

  last_cmd, k = 0.0, 0
  print("nav_sim running (Ctrl+C to stop)")
  while viewer is None or viewer.is_running():
    tick = time.perf_counter()
    try:
      while True:  # keep only the newest command
        msg = json.loads(sock.recv(1024))
        walker.command = np.clip([msg["vx"], msg["vy"], msg["wz"]],
                                 [-0.3, -0.3, -1.0], [0.8, 0.3, 1.0])
        last_cmd = tick
    except BlockingIOError:
      pass
    if tick - last_cmd > 0.5:  # no commands any more: stop
      walker.command = np.zeros(3)

    walker.control_step(model, data)
    mujoco.mj_step(model, data, nstep=walker.n_substeps)
    if data.qpos[2] < 0.4:
      print("robot fell, resetting")
      reset_robot(model, data, walker)

    if k % 5 == 0:  # 10 Hz
      x, y, yaw = pose(data)
      v = data.sensor("local_linvel_pelvis").data
      state = {"x": x, "y": y, "yaw": yaw, "vx": float(v[0]), "vy": float(v[1]),
               "wz": float(data.sensor("gyro_pelvis").data[2]),
               "ranges": lidar(model, data)}
      sock.sendto(json.dumps(state).encode(), SEND)
    k += 1
    if viewer is not None:
      viewer.sync()
    time.sleep(max(0.0, CTRL_DT - (time.perf_counter() - tick)))


if __name__ == "__main__":
  main()
