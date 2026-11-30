"""Preserve the frozen CPU environment while observing exact Clarabel inputs and outputs."""

import contextlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from envs.map_atlas.forest_pool import ForestPool
from experiments.direct_velocity_full_v1.contracts import ControlSpec, normalized_action_to_world, yaw_from_quaternion
from experiments.direct_velocity_full_v1.task_factory import ROOT, load_config
from experiments.rv1_range_cnn.checkpoint import capture, restore_environment
from experiments.rv1_range_cnn.environment import make_course_env
from feedforward import attach
from perception import ObservationBuilder
from sensor import use_parallel_lidar
from uk_qp_v2_layer import Parameters

HERE = Path(__file__).resolve().parent
ROOT_OUTPUT = HERE.parent
FAST = ROOT_OUTPUT / "stage4_diff_ukqp/stage4_1b_fast"
MIDDLEWARE = Path("/mnt/e/Postgraduate/Codex_documents/2026-11-10/files-pasted-by-the-user-codex/outputs")
BRAKING = MIDDLEWARE / "m2_vcrgp_formal/E1/model.json"
SCALE = np.array([.8, .8, .3], dtype=np.float32)
K = 36
CONTEXT = 6 + K * 5 + 4
SEED = 43

# The historical CLI modules have an import-time CPU guard. Load their CPU
# controller classes without leaving the visibility override active for training.
_cuda_visibility = os.environ.get("CUDA_VISIBLE_DEVICES")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
try:
    from decoupled_execution import Configuration, DecoupledExecution
finally:
    if _cuda_visibility is None:
        del os.environ["CUDA_VISIBLE_DEVICES"]
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = _cuda_visibility


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def log(path, data):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")


def rotate_local(world, cosine, sine):
    return np.array([cosine * world[0] + sine * world[1],
                     -sine * world[0] + cosine * world[1], world[2]], dtype=float)


def empty_context():
    context = np.zeros(CONTEXT, dtype=np.float32)
    context[-4] = 1.
    return context


class CPUInteraction:
    def __init__(self, *, training=True, device="cuda", map_spec=None):
        cfg = load_config()
        pool = ForestPool(ROOT / cfg["forest_pool_path"])
        self.pool_fingerprint = pool.fingerprint
        if map_spec is None:
            env = make_course_env(pool, training=training)
        else:
            from experiments.rv1_range_cnn.environment import RangeImageEnv
            env = RangeImageEnv(map_spec=map_spec)
        self.env = use_parallel_lidar(env)
        self.builder = ObservationBuilder(device, self.env.lidar.config, True)
        freeze = read(ROOT_OUTPUT / "uk_qp_v2_2_decoupled/summary_report.json")["freeze"]
        c1 = freeze["axes"]["horizontal"]["c1"]
        self.layer = DecoupledExecution(self.env, BRAKING,
            Configuration(Parameters(**freeze["parameters"]), c1, "Lat", False))
        self.env.controller = self.layer
        attach(self.layer, freeze["ff"])
        self.layer.snapshot = self.snapshot
        self.original_solve = self.layer.layer.solve
        self.layer.layer.solve = self.capture_solve
        self.flags = None
        self.capture_pending = None
        self.fallbacks = 0

    def snapshot(self):
        return dict(lower=self.layer.lower.snapshot(), velocity=self.layer.velocity.tolist(),
                    acceleration=self.layer.acceleration.tolist(), substep=self.layer.substep,
                    packet_sequence=None if self.layer.packet is None else self.layer.packet.sequence_id)

    def capture_solve(self, target, v0, a0, normals, caps, weight):
        plan = self.original_solve(target, v0, a0, normals, caps, weight)
        if self.flags is None:
            return plan
        yaw, intended = self.flags
        count = len(caps)
        check(count <= K, f"CPU halfspaces {count} exceed frozen GPU width")
        solver = self.layer.layer.templates[count].solver
        solution = solver.get_solution() if solver is not None else None
        check(solution is not None and str(solution.status) in ("Solved", "AlmostSolved")
              and np.isfinite(solution.x).all(), "CPU Clarabel has no finite terminal-horizon solution")
        horizon_jerk = np.asarray(solution.x[:12])
        velocities = plan.velocity + (self.layer.layer.steps[:, None] / 15) * plan.acceleration
        velocities += (self.layer.layer.vel_map @ horizon_jerk).reshape(4, 3)
        terminal_world = velocities[-1]
        c, s = np.cos(yaw), np.sin(yaw)
        context = empty_context()
        context[:6] = np.r_[v0, a0]
        context[6:6 + K*3].reshape(K, 3)[:count] = normals
        context[6 + K*3:6 + K*4][:count] = caps
        context[6 + K*4:6 + K*5][:count] = 1
        allowed = np.array_equal(target, intended)
        check(allowed or np.array_equal(target, np.zeros(3)), "Unexpected modification of RL command")
        safety_rhs = caps + (1. - self.layer.layer.steps[:, None] / 4) * np.maximum(normals @ v0 - caps, 0.)
        slack = np.asarray(solution.x[12:12+count])
        active = np.any(safety_rhs + slack - velocities @ normals.T <= 1e-7) or np.any(slack > 1e-7)
        context[-4:] = (c, s, float(allowed), float(active))
        self.fallbacks += int(plan.diagnostic["fallback"])
        self.capture_pending = dict(context=context, u_exec=(rotate_local(terminal_world, c, s) / SCALE).astype(np.float32),
                                    terminal_world=terminal_world, used_target=np.array(target), raw_target=intended,
                                    cpu_solver_ms=plan.diagnostic["elapsed_ms"], fallback=plan.diagnostic["fallback"])
        return plan

    def reset(self, seed=None):
        self.flags = None
        return self.env.reset(seed=seed)

    def step(self, raw):
        action = np.asarray(raw, dtype=np.float32)
        check(action.shape == (3,) and np.isfinite(action).all() and abs(action).max() <= 1.,
              "Behavior must supply clipped normalized intent")
        yaw = yaw_from_quaternion(self.env.base_env.quat[0])
        self.capture_pending = None
        self.flags = yaw, normalized_action_to_world(action, yaw)
        try:
            result = self.env.step(action)
        finally:
            self.flags = None
        check(self.capture_pending is not None, "No CPU QP context captured for environment step")
        return (*result, self.capture_pending)

    def encode(self, obs):
        return self.builder(obs).cpu().numpy()

    def checkpoint(self):
        return capture(self.env)

    def restore(self, data):
        self.flags = None
        return restore_environment(self.env, data)

    def finish(self, info):
        reason = info["done_reason"]
        self.env.record_episode_outcome(reason == "success", collision=info["collision"], done_reason=reason)

    def close(self):
        self.env.close()

    @contextlib.contextmanager
    def managed(self):
        try:
            yield self
        finally:
            self.close()


def audit_config():
    cfg = load_config()
    td = cfg["td3"]
    check((td["buffer_size"], td["success_replay_size"], td["batch_size"], td["actor_lr"], td["critic_lr"],
           td["policy_delay"]) == (60000, 20000, 256, .0003, .0003, 2), "Frozen TD3 configuration mismatch")
    control = ControlSpec(**cfg["control_spec"])
    check((cfg["seed"], control.max_xy_mps, control.max_z_mps)
          == (SEED, .8, .3), "Frozen curriculum or envelope mismatch")
    report = read(FAST / "stage4_1b_gate_report.json")
    check(report["passed_all"] and report["selected_track"] == "track_b"
          and report["action"] == "v_H" and report["differentiation"] == "implicit_fp",
          "Stage 4.1b solver has not passed all gates")
    import hashlib

    actual = hashlib.sha256((FAST / "fused_uk_qp_cuda.cu").read_bytes()).hexdigest()
    check(actual == report["tracks"]["track_b"]["settings"]["cuda_source_sha256"], "Frozen CUDA source mismatch")
    check("RTX 4080 SUPER" in torch.cuda.get_device_name(), "Required GPU unavailable")
    return cfg
