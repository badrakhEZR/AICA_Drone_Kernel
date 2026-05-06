# AICA_Drone_Kernel
Simulation / Research prototype
#!/usr/bin/env python3
"""
AICA Omega V41 — ROS2 Drone Autonomy Research Prototype

A simulation-oriented autonomy kernel for experimental UAV control workflows.

Features:
- Multi-rate control architecture: 100Hz control, 10Hz watchdog, 5Hz planning, 2Hz mission logic
- Control Barrier Function inspired velocity safety projection
- Slew-rate limiting for smooth velocity commands
- Fault detection for odometry spikes, vision stalls, power telemetry divergence, RT starvation, and critical battery
- Flight recorder with JSONL forensic dumps
- Zero-copy vision process using shared memory
- Utility-based action selection: hover, descend, return-to-home, mission, swarm follow, parachute
- Parachute deployment abstraction via ROS2 Bool topic

Warning:
This project is for research, simulation, and portfolio demonstration only.
It is not flight-certified and must not be used on real aircraft without proper safety review,
hardware-in-the-loop testing, legal compliance, and professional supervision.
"""

import os
import sys
import time
import json
import signal
import queue
import atexit
import logging
import threading
import multiprocessing as mp

from collections import deque
from enum import IntEnum
from logging.handlers import RotatingFileHandler
from multiprocessing.shared_memory import SharedMemory

import psutil
import numpy as np
import torch

import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from cv_bridge import CvBridge

from sensor_msgs.msg import Image
from std_msgs.msg import Bool, Float32MultiArray
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from mavros_msgs.srv import CommandBool


# ==============================================================================
# CONFIG
# ==============================================================================

LOG_DIR = os.getenv("AICA_LOG_DIR", "/tmp/aica_drone")
PARACHUTE_TOPIC = os.getenv("AICA_PARACHUTE_TOPIC", "/aica/parachute/deploy")

MODEL_PATH_YOLO = os.getenv("AICA_YOLO_MODEL", "/home/aica/models/yolov8n.pt")
MODEL_PATH_POLICY = os.getenv("AICA_POLICY_MODEL", "/home/aica/models/policy.ts")

MAX_SAFE_VELOCITY = 3.0
CONTROL_PERIOD_SEC = 0.01

LOW_BATTERY_RTH_VOLTAGE = 22.0
CRITICAL_BATTERY_VOLTAGE = 20.8

VISION_STALL_SEC = 1.5
POWER_STALL_SEC = 1.0
RT_HEARTBEAT_MAX_LAG_SEC = 0.05

PARACHUTE_MIN_ALTITUDE_M = 8.0


# ==============================================================================
# LOGGING / SIGNALS
# ==============================================================================

os.makedirs(f"{LOG_DIR}/flight_records", exist_ok=True)


class JSONFormatter(logging.Formatter):
    def format(self, record):
        return json.dumps({
            "ts": self.formatTime(record, self.datefmt),
            "lvl": record.levelname,
            "th": record.threadName,
            "msg": record.getMessage(),
        })


logger = logging.getLogger("AICA_OMEGA_V41")
logger.setLevel(logging.INFO)

if not logger.handlers:
    fh = RotatingFileHandler(
        f"{LOG_DIR}/omega_v41.log",
        maxBytes=20 * 1024 * 1024,
        backupCount=5,
    )
    fh.setFormatter(JSONFormatter())

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))

    logger.addHandler(fh)
    logger.addHandler(sh)


_shutdown_flag = threading.Event()
_mp_shutdown_flag = mp.Event()


def signal_handler(sig, frame):
    logger.critical(f"OS SIGNAL {sig} RECEIVED. EMERGENCY SHUTDOWN.")
    _shutdown_flag.set()
    _mp_shutdown_flag.set()
    sys.exit(0)


signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)


def lock_system_to_realtime():
    """
    Best-effort realtime setup.
    This may fail without root privileges. That is acceptable for simulation.
    """
    try:
        psutil.Process().cpu_affinity([2, 3])
        os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(90))
        logger.info("RT scheduler locked: SCHED_FIFO priority 90 on cores 2,3")
    except Exception as exc:
        logger.warning(f"RT lock failed. Run as root/sudo for RT scheduling: {exc}")


# ==============================================================================
# SAFETY MATH / CONTROL
# ==============================================================================

class SafeMath:
    EPSILON = 1e-6

    @staticmethod
    def is_finite(vec) -> bool:
        return bool(np.all(np.isfinite(vec)))

    @staticmethod
    def normalize(vec: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(vec)
        return np.zeros_like(vec) if norm < SafeMath.EPSILON else vec / norm

    @staticmethod
    def sanitize(vec: np.ndarray, fallback: np.ndarray) -> np.ndarray:
        if not SafeMath.is_finite(vec):
            logger.error("Math corruption detected. Using fallback vector.")
            return np.copy(fallback)
        return vec


class ControlBarrierFunction:
    """
    O(1) closed-form QP-lite velocity projection for simple obstacle avoidance.

    This is a simplified safety projection, not a certified CBF implementation.
    """

    def __init__(self):
        self.v_safe = np.zeros(3, dtype=np.float64)

    def apply(
        self,
        v_cmd: np.ndarray,
        pos: np.ndarray,
        obs_pos: np.ndarray,
        d_min: float = 1.5,
        gamma: float = 1.0,
    ) -> np.ndarray:
        dp = pos - obs_pos
        dist = np.linalg.norm(dp)

        if dist < 1e-3:
            np.copyto(self.v_safe, v_cmd)
            return self.v_safe

        n = dp / dist
        h = dist - d_min

        # Constraint: n^T v + gamma * h >= 0
        h_dot = np.dot(n, v_cmd)
        violation = -h_dot - (gamma * h)

        if violation > 0:
            np.copyto(self.v_safe, v_cmd + (violation * n))
        else:
            np.copyto(self.v_safe, v_cmd)

        norm_v = np.linalg.norm(self.v_safe)
        if norm_v > MAX_SAFE_VELOCITY:
            np.multiply(self.v_safe, MAX_SAFE_VELOCITY / norm_v, out=self.v_safe)

        return self.v_safe


class SlewRateLimiter:
    def __init__(self, max_accel: float = 2.5):
        self.max_accel = max_accel
        self.last_val = np.zeros(3, dtype=np.float64)
        self.safe_target = np.zeros(3, dtype=np.float64)
        self.last_time = time.perf_counter()

    def limit(self, target: np.ndarray) -> np.ndarray:
        now = time.perf_counter()
        dt = max(now - self.last_time, SafeMath.EPSILON)

        delta = target - self.last_val
        norm_delta = np.linalg.norm(delta)
        max_delta = self.max_accel * dt

        if norm_delta > max_delta:
            np.multiply(delta, max_delta / norm_delta, out=delta)

        np.add(self.last_val, delta, out=self.safe_target)
        np.copyto(self.last_val, self.safe_target)
        self.last_time = now

        return self.safe_target


# ==============================================================================
# STATE ESTIMATION / FAULTS / FLIGHT RECORDER
# ==============================================================================

class PowerEKF:
    """
    Lightweight power telemetry EKF prototype.
    State: [voltage, drop_rate, load_factor]
    """

    def __init__(self, dt: float = 0.02):
        self.dt = dt
        self.x = np.array([[24.0], [0.0], [1.0]], dtype=np.float64)
        self.P = np.eye(3, dtype=np.float64) * 0.1
        self.Q = np.diag([1e-5, 1e-4, 1e-2])
        self.R = np.diag([1e-2, 5e-2])
        self.consumed_mah = 0.0

    def update(self, v_meas: float, load_meas: float):
        if not SafeMath.is_finite([v_meas, load_meas]):
            return self.x[0, 0], self.x[1, 0], self.consumed_mah

        F = np.array([
            [1.0, -self.dt * self.x[2, 0], -self.dt * self.x[1, 0]],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ])

        self.x[0, 0] -= self.x[1, 0] * self.x[2, 0] * self.dt
        self.P = F @ self.P @ F.T + self.Q

        H = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ])

        y = np.array([[v_meas], [load_meas]]) - H @ self.x
        S = H @ self.P @ H.T + self.R

        try:
            s_inv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            s_inv = np.eye(2)

        K = self.P @ H.T @ s_inv
        self.x += K @ y
        self.P = (np.eye(3) - K @ H) @ self.P

        current_a = max(0.0, self.x[2, 0] * 50.0)
        self.consumed_mah += current_a * (self.dt / 3600.0) * 1000.0

        return self.x[0, 0], self.x[1, 0], self.consumed_mah


class FaultDetectionEngine:
    def __init__(self):
        self.ema_vel = np.zeros(3, dtype=np.float64)
        self.ema_var = np.zeros(3, dtype=np.float64)
        self.faults = {
            "sensor_freeze": False,
            "odom_spike": False,
            "vision_stall": False,
            "ekf_divergence": False,
            "critical_battery": False,
            "rt_starvation": False,
        }

    def update(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        v_bat: float,
        t_odom: float,
        t_vis: float,
        t_pwr: float,
        rt_lag: float = 0.0,
    ):
        now = time.perf_counter()

        self.faults["vision_stall"] = (now - t_vis) > VISION_STALL_SEC
        self.faults["ekf_divergence"] = (now - t_pwr) > POWER_STALL_SEC
        self.faults["critical_battery"] = bool(v_bat < CRITICAL_BATTERY_VOLTAGE)
        self.faults["rt_starvation"] = bool(rt_lag > RT_HEARTBEAT_MAX_LAG_SEC)

        alpha = 0.1
        delta = vel - self.ema_vel
        np.add((1 - alpha) * self.ema_vel, alpha * vel, out=self.ema_vel)

        new_var = (1 - alpha) * self.ema_var + alpha * (delta ** 2)
        np.copyto(self.ema_var, new_var)

        self.faults["odom_spike"] = bool(
            np.any(np.abs(delta) > 3.0 * np.sqrt(self.ema_var + 1e-3))
        )

        self.faults["sensor_freeze"] = bool(
            not SafeMath.is_finite(pos) or not SafeMath.is_finite(vel)
        )

        return dict(self.faults)


class FlightRecorder:
    def __init__(self):
        self.buffer = deque(maxlen=500)

    def log(self, state: dict, action: IntEnum, faults: dict):
        try:
            self.buffer.append({
                "ts": time.perf_counter(),
                "pos": state["pos"].tolist(),
                "vel": state["vel"].tolist(),
                "v_bat": float(state["v_clean"]),
                "action": int(action),
                "faults": faults,
                "parachute_deployed": bool(state.get("parachute_deployed", False)),
            })
        except Exception as exc:
            logger.error(f"FlightRecorder log failed: {exc}")

    def dump(self):
        dump_file = f"{LOG_DIR}/flight_records/dump_{int(time.time())}.jsonl"
        try:
            with open(dump_file, "w", encoding="utf-8") as f:
                for entry in list(self.buffer):
                    f.write(json.dumps(entry) + "\n")
            logger.critical(f"Forensics dumped to {dump_file}")
        except Exception as exc:
            logger.error(f"FlightRecorder dump failed: {exc}")


# ==============================================================================
# VISION / SWARM
# ==============================================================================

class ZeroCopyVision:
    def __init__(self, shape=(480, 640, 3)):
        self.shape = shape
        self.dtype = np.uint8
        self.size = int(np.prod(shape) * np.dtype(self.dtype).itemsize)
        self._cleaned = False

        self.shm_name = "aica_vision_shm"

        try:
            self.shm = SharedMemory(name=self.shm_name, create=True, size=self.size)
        except FileExistsError:
            tmp = SharedMemory(name=self.shm_name)
            tmp.close()
            tmp.unlink()
            self.shm = SharedMemory(name=self.shm_name, create=True, size=self.size)

        self.frame_buffer = np.ndarray(shape, dtype=self.dtype, buffer=self.shm.buf)
        self.frame_ready = mp.Event()
        self.res_q = mp.Queue(maxsize=5)

        self.proc = mp.Process(
            target=self._daemon,
            args=(self.shm.name, self.frame_ready, self.res_q, _mp_shutdown_flag),
        )
        self.proc.daemon = True
        self.proc.start()

        atexit.register(self.cleanup)

    def _daemon(self, shm_name, event, q, mp_shutdown):
        try:
            from ultralytics import YOLO
        except Exception as exc:
            print(f"[AICA Vision] ultralytics import failed: {exc}")
            return

        shm = SharedMemory(name=shm_name)
        buf = np.ndarray(self.shape, dtype=self.dtype, buffer=shm.buf)

        try:
            model = YOLO(MODEL_PATH_YOLO)
        except Exception as exc:
            print(f"[AICA Vision] YOLO model load failed: {exc}")
            return

        fps_limit = 1.0 / 10.0
        last_infer = 0.0

        while not mp_shutdown.is_set():
            if not event.wait(timeout=1.0):
                continue

            event.clear()
            now = time.perf_counter()

            if now - last_infer < fps_limit:
                continue

            last_infer = now

            try:
                results = model.track(buf.copy(), persist=True, verbose=False)

                while True:
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        break

                detections = []
                if len(results) > 0 and results[0].boxes is not None:
                    for b in results[0].boxes:
                        detections.append({
                            "cls": int(b.cls[0]),
                            "id": int(b.id[0]) if b.id is not None else -1,
                        })

                q.put(detections)

            except Exception as exc:
                print(f"[AICA Vision] inference failed: {exc}")

    def push_frame(self, frame: np.ndarray):
        if frame.shape == self.shape and not self.frame_ready.is_set():
            np.copyto(self.frame_buffer, frame)
            self.frame_ready.set()

    def get_latest(self):
        res = None
        while True:
            try:
                res = self.res_q.get_nowait()
            except queue.Empty:
                break
        return res

    def cleanup(self):
        if self._cleaned:
            return

        self._cleaned = True

        try:
            self.shm.close()
            self.shm.unlink()
        except Exception:
            pass


class SwarmLayer:
    """
    O(1) bounded swarm coordinator.
    Peer vector: [ts, px, py, pz, vx, vy, vz, int_x, int_y, int_z]
    """

    def __init__(self, max_peers: int = 10):
        self.max_peers = max_peers
        self.peers = np.zeros((max_peers, 10), dtype=np.float64)
        self.repulsion_vector = np.zeros(3, dtype=np.float64)

    def update_peer(self, peer_id: int, state_vector: np.ndarray):
        np.copyto(self.peers[peer_id % self.max_peers], state_vector)

    def compute_cbf_repulsion(self, my_pos: np.ndarray, d_min: float = 2.0):
        self.repulsion_vector.fill(0.0)
        now = time.perf_counter()

        for i in range(self.max_peers):
            if now - self.peers[i, 0] > 2.0:
                continue

            dp = my_pos - self.peers[i, 1:4]
            dist = np.linalg.norm(dp)

            if dist < 1e-3 or dist > (d_min * 2):
                continue

            force = (d_min * 2 - dist) / (dist ** 2)
            self.repulsion_vector += (dp / dist) * force

        return self.repulsion_vector


# ==============================================================================
# RL / PLANNING / UTILITY AI / PARACHUTE
# ==============================================================================

class RLEngine:
    def __init__(self, buffer_size: int = 5000):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.active = False

        try:
            self.model = torch.jit.load(MODEL_PATH_POLICY, map_location=self.device)
            self.model.eval()
            self.active = True
            logger.info(f"RL policy loaded from {MODEL_PATH_POLICY}")
        except Exception as exc:
            self.model = None
            logger.warning(f"RL policy not active: {exc}")

        self.state_in = np.zeros(12, dtype=np.float32)
        self.action_out = np.zeros(3, dtype=np.float32)

        self.buf_size = buffer_size
        self.exp_idx = 0
        self.exp_state = np.zeros((buffer_size, 12), dtype=np.float32)
        self.exp_action = np.zeros((buffer_size, 3), dtype=np.float32)
        self.exp_reward = np.zeros(buffer_size, dtype=np.float32)

    def infer_async(self, state_vec: np.ndarray):
        np.copyto(self.state_in, state_vec.astype(np.float32))

        if self.active and self.model is not None:
            with torch.no_grad():
                tensor = torch.from_numpy(self.state_in).to(self.device).unsqueeze(0)
                res = self.model(tensor).squeeze(0).cpu().numpy()
                np.copyto(self.action_out, res)

        return self.action_out

    def log_experience(self, state: np.ndarray, action: np.ndarray, reward: float):
        self.exp_state[self.exp_idx] = state.astype(np.float32)
        self.exp_action[self.exp_idx] = action.astype(np.float32)
        self.exp_reward[self.exp_idx] = float(reward)
        self.exp_idx = (self.exp_idx + 1) % self.buf_size


class GoalOrientedPlanner:
    def __init__(self):
        self.waypoints = np.zeros((50, 3), dtype=np.float64)
        self.wp_idx = 0
        self.wp_count = 0
        self.current_goal_vector = np.zeros(3, dtype=np.float64)

    def load_mission(self, wps: np.ndarray):
        self.wp_count = min(len(wps), 50)
        self.waypoints[:self.wp_count] = wps[:self.wp_count]
        self.wp_idx = 0

    def plan_tick(self, pos: np.ndarray):
        if self.wp_idx < self.wp_count:
            if np.linalg.norm(self.waypoints[self.wp_idx] - pos) < 1.0:
                self.wp_idx += 1

            if self.wp_idx < self.wp_count:
                np.copyto(self.current_goal_vector, self.waypoints[self.wp_idx])

        return self.current_goal_vector


class Action(IntEnum):
    HOVER = 0
    DESCEND = 1
    RTH = 2
    MISSION_CLASSICAL = 3
    MISSION_RL = 4
    SWARM_FOLLOW = 5
    PARACHUTE = 6


class ParachuteController:
    """
    Hardware-agnostic parachute deployment abstraction.

    In real hardware, this topic should be connected to a verified parachute deployment
    microcontroller or safety module. This class only publishes an intent signal.
    """

    def __init__(self, node: Node):
        self.node = node
        self.deployed = False
        self.deploy_pub = node.create_publisher(Bool, PARACHUTE_TOPIC, 10)

    def deploy(self, reason: str) -> bool:
        if self.deployed:
            return False

        msg = Bool()
        msg.data = True
        self.deploy_pub.publish(msg)

        self.deployed = True
        logger.critical(f"PARACHUTE DEPLOY COMMAND PUBLISHED. reason={reason}")

        return True


class UtilityAI:
    def __init__(self):
        self.weights = np.array([10.0, 5.0, 2.0, -10.0], dtype=np.float64)
        self.scores = np.zeros(len(Action), dtype=np.float64)

    def evaluate(self, state: dict, faults: dict) -> Action:
        self.scores.fill(0.0)

        v_bat = float(state["v_clean"])
        altitude = float(state["pos"][2])
        dist_home = np.linalg.norm(state["home"][:2] - state["pos"][:2])
        fault_count = sum(bool(v) for v in faults.values())

        severe_fault = (
            faults.get("rt_starvation", False)
            or faults.get("critical_battery", False)
            or (faults.get("odom_spike", False) and faults.get("vision_stall", False))
            or fault_count >= 3
        )

        if severe_fault and altitude >= PARACHUTE_MIN_ALTITUDE_M:
            self.scores[Action.PARACHUTE] = 1_000.0

        self.scores[Action.HOVER] = (5.0 if altitude > 1.0 else 0.0) + (fault_count * 5.0)

        if fault_count > 1:
            self.scores[Action.DESCEND] = 100.0

        rth_urgency = max(0.0, LOW_BATTERY_RTH_VOLTAGE - v_bat) * 2.0
        rth_urgency += 1.0 if dist_home > 45.0 else 0.0
        self.scores[Action.RTH] = rth_urgency * self.weights[0]

        if fault_count == 0:
            if v_bat > 21.5:
                self.scores[Action.MISSION_RL] = self.weights[1] * 2.0
            if v_bat > 21.0:
                self.scores[Action.MISSION_CLASSICAL] = self.weights[1] * 1.5

        return Action(int(np.argmax(self.scores)))


# ==============================================================================
# BLACKBOX STATE
# ==============================================================================

class TelemetryBlackbox:
    def __init__(self):
        self._lock = threading.Lock()
        now = time.perf_counter()

        self.state = {
            "pos": np.zeros(3, dtype=np.float64),
            "vel": np.zeros(3, dtype=np.float64),
            "home": np.zeros(3, dtype=np.float64),
            "v_clean": 24.0,
            "drop_rate": 0.0,
            "mah_consumed": 0.0,
            "lidar": np.zeros(3, dtype=np.float64),
            "ekf_time": now,
            "vis_time": now,
            "pwr_time": now,
            "rt_heartbeat": now,
            "last_rt_lag": 0.0,
            "faults": {},
            "emergency_kill": False,
            "parachute_deployed": False,
        }

    def update(self, key: str, value):
        with self._lock:
            self.state[key] = value

    def get_snapshot(self) -> dict:
        with self._lock:
            return {
                key: (np.copy(value) if isinstance(value, np.ndarray) else value)
                for key, value in self.state.items()
            }


# ==============================================================================
# ROS2 NODE
# ==============================================================================

class OmegaV41Node(Node):
    def __init__(self):
        super().__init__("omega_v41_core")

        lock_system_to_realtime()

        self.bb = TelemetryBlackbox()

        self.ekf = PowerEKF()
        self.vision = ZeroCopyVision()
        self.cbf = ControlBarrierFunction()
        self.slew = SlewRateLimiter()
        self.swarm = SwarmLayer()
        self.rl = RLEngine()
        self.goap = GoalOrientedPlanner()
        self.utility_ai = UtilityAI()
        self.fault_engine = FaultDetectionEngine()
        self.recorder = FlightRecorder()
        self.bridge = CvBridge()
        self.parachute = ParachuteController(self)

        self.active_action = Action.HOVER
        self.v_target = np.zeros(3, dtype=np.float64)

        self.create_subscription(
            Odometry,
            "/mavros/local_position/odom",
            self._odom_cb,
            10,
        )
        self.create_subscription(
            Image,
            "/camera/image_raw",
            self._img_cb,
            10,
        )
        self.create_subscription(
            Float32MultiArray,
            "/aica/sensor/power",
            self._pwr_cb,
            10,
        )

        self.vel_pub = self.create_publisher(
            TwistStamped,
            "/mavros/setpoint_velocity/cmd_vel",
            10,
        )

        self.arming_client = self.create_client(
            CommandBool,
            "/mavros/cmd/arming",
        )

        threading.Thread(target=self.rt_100hz_control, daemon=True, name="T_100Hz").start()
        threading.Thread(target=self.plan_5hz_loop, daemon=True, name="T_5Hz").start()
        threading.Thread(target=self.mission_2hz_loop, daemon=True, name="T_2Hz").start()
        threading.Thread(target=self.watchdog_10hz_loop, daemon=True, name="T_10Hz").start()

        logger.info("AICA Omega V41 node initialized.")

    def _odom_cb(self, msg: Odometry):
        new_pos = np.array([
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
            msg.pose.pose.position.z,
        ], dtype=np.float64)

        new_vel = np.array([
            msg.twist.twist.linear.x,
            msg.twist.twist.linear.y,
            msg.twist.twist.linear.z,
        ], dtype=np.float64)

        old_state = self.bb.get_snapshot()

        if np.linalg.norm(new_pos - old_state["pos"]) > 5.0:
            logger.warning("Odometry outlier rejected.")
            return

        self.bb.update("pos", new_pos)
        self.bb.update("vel", new_vel)
        self.bb.update("ekf_time", time.perf_counter())

    def _img_cb(self, msg: Image):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            self.vision.push_frame(frame)
        except Exception as exc:
            logger.error(f"Image callback failed: {exc}")

    def _pwr_cb(self, msg: Float32MultiArray):
        try:
            if len(msg.data) < 2:
                logger.warning("Power message ignored: expected [voltage, load].")
                return

            v, dr, mah = self.ekf.update(float(msg.data[0]), float(msg.data[1]))

            self.bb.update("v_clean", v)
            self.bb.update("drop_rate", dr)
            self.bb.update("mah_consumed", mah)
            self.bb.update("pwr_time", time.perf_counter())

        except Exception as exc:
            logger.error(f"Power callback failed: {exc}")

    def _request_disarm(self):
        try:
            req = CommandBool.Request()
            req.value = False
            self.arming_client.call_async(req)
        except Exception as exc:
            logger.error(f"Disarm request failed: {exc}")

    def rt_100hz_control(self):
        start_t = time.perf_counter()
        ticks = 0

        while not _shutdown_flag.is_set():
            now = time.perf_counter()
            self.bb.update("rt_heartbeat", now)
            state = self.bb.get_snapshot()

            if state.get("emergency_kill", False):
                self.v_target.fill(0.0)

            else:
                if self.active_action == Action.PARACHUTE:
                    deployed_now = self.parachute.deploy("utility_ai_severe_fault")
                    self.bb.update("parachute_deployed", True)
                    self.bb.update("emergency_kill", True)

                    self.v_target = np.array([0.0, 0.0, 0.0], dtype=np.float64)
                    self._request_disarm()

                    if deployed_now:
                        self.recorder.dump()

                elif self.active_action == Action.DESCEND:
                    alt = max(0.0, state["pos"][2])
                    desc_rate = max(0.2, 1.5 * (1.0 - np.exp(-alt / 3.0)))
                    self.v_target = np.array([0.0, 0.0, -desc_rate], dtype=np.float64)

                elif self.active_action == Action.HOVER:
                    self.v_target.fill(0.0)

                elif self.active_action == Action.RTH:
                    vec = state["home"] - state["pos"]

                    if np.linalg.norm(vec[:2]) > 1.0:
                        vec[2] = 10.0 - state["pos"][2]
                        self.v_target = SafeMath.normalize(vec) * 2.0
                    else:
                        self.v_target = np.array([0.0, 0.0, -0.5], dtype=np.float64)

                elif self.active_action == Action.MISSION_CLASSICAL:
                    dp = self.goap.current_goal_vector - state["pos"]
                    self.v_target = SafeMath.normalize(dp) * 2.0

                elif self.active_action == Action.MISSION_RL:
                    dp = self.goap.current_goal_vector - state["pos"]
                    base_v = SafeMath.normalize(dp) * 2.0
                    np.add(base_v, self.rl.action_out, out=self.v_target)

                elif self.active_action == Action.SWARM_FOLLOW:
                    self.v_target = self.swarm.repulsion_vector

            self.v_target = SafeMath.sanitize(
                self.v_target,
                fallback=np.array([0.0, 0.0, -0.3], dtype=np.float64),
            )

            obs_pos = state["pos"] + state["lidar"]

            safe_v = self.cbf.apply(
                self.v_target,
                state["pos"],
                obs_pos,
                d_min=1.2,
                gamma=1.5,
            )

            smooth_v = self.slew.limit(safe_v)
            smooth_v[np.abs(smooth_v) < 0.05] = 0.0

            try:
                t = TwistStamped()
                t.header.stamp = self.get_clock().now().to_msg()
                t.twist.linear.x = float(smooth_v[0])
                t.twist.linear.y = float(smooth_v[1])
                t.twist.linear.z = float(smooth_v[2])
                self.vel_pub.publish(t)

                self.recorder.log(state, self.active_action, state.get("faults", {}))

            except Exception as exc:
                logger.error(f"Control publish/log failed: {exc}")

            ticks += 1
            sleep_t = (start_t + ticks * CONTROL_PERIOD_SEC) - time.perf_counter()

            if sleep_t > 0:
                time.sleep(sleep_t)
            else:
                ticks = 0
                start_t = time.perf_counter()

    def plan_5hz_loop(self):
        while not _shutdown_flag.is_set():
            try:
                state = self.bb.get_snapshot()
                self.goap.plan_tick(state["pos"])

                rl_input = np.concatenate([
                    state["pos"],
                    state["vel"],
                    self.goap.current_goal_vector,
                    state["lidar"],
                ])

                self.rl.infer_async(rl_input)

                dist = np.linalg.norm(self.goap.current_goal_vector - state["pos"])
                reward = -0.1 * np.linalg.norm(self.v_target) - dist
                self.rl.log_experience(rl_input, self.v_target, reward)

            except Exception as exc:
                logger.error(f"Planner loop failed: {exc}")

            time.sleep(0.2)

    def mission_2hz_loop(self):
        while not _shutdown_flag.is_set():
            try:
                state = self.bb.get_snapshot()

                new_vis = self.vision.get_latest()
                if new_vis is not None:
                    self.bb.update("vis_time", time.perf_counter())

                faults = self.fault_engine.update(
                    state["pos"],
                    state["vel"],
                    state["v_clean"],
                    state["ekf_time"],
                    state["vis_time"],
                    state["pwr_time"],
                    state.get("last_rt_lag", 0.0),
                )

                self.bb.update("faults", faults)
                self.active_action = self.utility_ai.evaluate(state, faults)

            except Exception as exc:
                logger.error(f"Mission loop failed: {exc}")

            time.sleep(0.5)

    def watchdog_10hz_loop(self):
        while not _shutdown_flag.is_set():
            try:
                hb_lag = time.perf_counter() - self.bb.get_snapshot()["rt_heartbeat"]
                self.bb.update("last_rt_lag", hb_lag)

                if hb_lag > RT_HEARTBEAT_MAX_LAG_SEC:
                    logger.critical(
                        f"CPU starvation detected ({hb_lag * 1000:.1f}ms). Forcing disarm."
                    )
                    self._request_disarm()
                    self.bb.update("emergency_kill", True)

            except Exception as exc:
                logger.error(f"Watchdog loop failed: {exc}")

            time.sleep(0.1)


# ==============================================================================
# EXECUTION
# ==============================================================================

def main():
    rclpy.init()
    node = OmegaV41Node()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)

    try:
        executor.spin()

    except KeyboardInterrupt:
        logger.info("Keyboard interrupt caught.")

    except Exception as exc:
        logger.fatal(f"Kernel panic: {exc}")
        node.recorder.dump()

    finally:
        _shutdown_flag.set()
        _mp_shutdown_flag.set()

        try:
            node.vision.cleanup()
        except Exception:
            pass

        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
