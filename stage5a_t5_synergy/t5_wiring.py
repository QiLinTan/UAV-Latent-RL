"""Local T5 adapters for the frozen TD3, solver and interaction code."""

from pathlib import Path
from types import FunctionType, MethodType

import numpy as np
import torch

import fallback_interaction
import modulation_v22 as v22
from context_replay import ContextReplay
from dynamic_v22 import (WIDTH, DynamicBuilder, attach_frame_observer as archived_observer,
                         dynamic_forward, unpack_dynamic)
from wired_td3 import WiredTD3
from wiring_environment import read


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PERCEPTION = ROOT.parent / "感知/work/msgp_conv7_circ16"
GROUP = "T5-Diff-UKQP"
TICKET = "Stage5A-Tier2-T5-Seed43-240k"
RUN = HERE / "runs/t5_diff_ukqp_seed43_240k"
PREFLIGHT = HERE / "preflight_t5_ukqp_audit.json"
NODES = (40000, 80000, 120000, 160000, 200000, 240000)


def bind(function, **overrides):
    """Give the archived function local dependencies without modifying its module."""
    namespace = {**function.__globals__, **overrides}
    result = FunctionType(function.__code__, namespace, function.__name__,
                          function.__defaults__, function.__closure__)
    result.__kwdefaults__ = function.__kwdefaults__
    return result


def calibration():
    root = ROOT / "uk_qp_stage3_speed_calib"
    derivation = read(root / "envelope_derivation.json")
    summary = read(root / "summary_report.json")
    direct = read(PERCEPTION / "t4_benchmark/phase3_offline_preview/calibration_check.json")
    arm = "UK-QP-V2.2"
    speed = .8
    archive = summary["zero_drift_regression"][arm]["archived_protocol_distance_m"]
    fit = derivation["models"][arm]["braking_fits"]["X"]
    sample = next(row for row in fit["samples"] if row["command_mps"] == speed)
    fitted = fit["c2"] * speed**2 + fit["c1"] * speed + fit["c0"]
    constants = dict(r_safe=v22.SAFE, tau_d=v22.TAU, R_N=v22.NEAR, R_max=v22.FAR, d0=v22.GOAL_DECAY,
                     kappa_near=v22.KAPPA_NEAR, kappa_far=v22.KAPPA_FAR, z_ground_eps=v22.GROUND_EPS,
                     d_soft=v22.SOFT, radial_m=list(v22.RADIAL))
    assert list(constants.values()) == [.162, .0784, 1.4, 8., 1.2, 2., 1.5, .05, .05, [1., 2.4]]
    assert direct["requested_tau_d_s"] == derivation["tau_delay_s"]["A"] == v22.TAU
    assert abs(1 / 15 + direct["requested_cpu_component_s"] - v22.TAU) < 1e-5
    assert not direct["includes_frame_wait_cpu_latency_body_or_margin"]
    net = archive - speed / 15
    assert abs(net - .388521) < 5e-7 and abs(fitted - .390438) < 5e-7
    return dict(constants=constants, archived_delay_inclusive_m=archive, decision_delay_s=1/15,
                inference_delay_component_s=direct["requested_cpu_component_s"],
                removed_delay_displacement_m=speed/15, d_brake_0p8_ukqp_m=net,
                fit_at_0p8_m=fitted, independent_brake_switch_sample=sample,
                previous_direct_constant_m=v22.BRAKE, previous_direct_measurement_m=direct["d_brake_0_8_m"],
                selection="Matched 0.8 m/s archived rollout minus one commanded decision interval; "
                          "independent post-switch sample corroborates the result. The multi-speed fit is a cross-check.",
                sources=[str(root / "envelope_derivation.json"), str(root / "summary_report.json"),
                         str(PERCEPTION / "t4_benchmark/phase3_offline_preview/calibration_check.json")])


BRAKE = calibration()["d_brake_0p8_ukqp_m"]
motion_risk = bind(v22.motion_risk, BRAKE=BRAKE)
ground_risk = bind(v22.ground_risk, motion_risk=motion_risk)
scores = bind(v22.scores, motion_risk=motion_risk, ground_risk=ground_risk)
state_scores = bind(v22.state_scores, scores=scores)

attach_frame_observer = bind(archived_observer, state_scores=state_scores)


def unpack(batch, use_far_branch):
    if not use_far_branch or batch.shape[-1] != WIDTH:
        raise ValueError("T5 observations require the 784 frozen features and six modulation fields")
    return unpack_dynamic(batch)


def enable_dynamic(*networks):
    for network in networks:
        encoder = network.encoder
        encoder.forward = MethodType(dynamic_forward, encoder)


class T5Agent(WiredTD3):
    def __init__(self, cfg, group, executor, device="cuda"):
        super().__init__(cfg, group, executor, device)
        self.dim = WIDTH
        enable_dynamic(self.actor, self.critic, self.actor_target, self.critic_target)

    @torch.no_grad()
    def raw_action(self, observation):
        batch = torch.as_tensor(observation, device=self.device).reshape(1, self.dim)
        return self.actor(unpack_dynamic(batch))[0].cpu().numpy()

    update_batch = bind(WiredTD3.update_batch, unpack=unpack)


class T5Replay(ContextReplay):
    def __init__(self, td, seed):
        super().__init__(td, seed)
        for ring in (self.main, *self.success):
            ring.states = np.empty((ring.capacity, WIDTH), dtype=np.float32)
            ring.next_states = np.empty_like(ring.states)


class T5Interaction(fallback_interaction.FallbackInteraction):
    def __init__(self, group=GROUP, *, executor=None, retry_maxtime=True, device="cuda", **kwargs):
        super().__init__(group, executor=executor, retry_maxtime=True, device=device,
                         events=HERE / "solver_fallback_events.jsonl",
                         retry_events=HERE / "solver_retry_events.jsonl", **kwargs)
        self.builder = DynamicBuilder(device, self.env.lidar.config, True)
        attach_frame_observer(self.env)

    restore = bind(fallback_interaction.FallbackInteraction.restore, BLACKBOX=GROUP)
    restore_bullet_boundary = bind(fallback_interaction.FallbackInteraction.restore_bullet_boundary, HERE=HERE)


def modulation_summary(frames):
    matrix = np.asarray(frames, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != 6 or not np.isfinite(matrix).all():
        raise ValueError("Invalid T5 modulation telemetry")
    out = {key: float(matrix[:, i].mean()) for i, key in enumerate(v22.RESULT_FIELDS[:4])}
    for i, key in enumerate(v22.RESULT_FIELDS[4:], 4):
        col = matrix[:, i]
        out[key] = dict(mean=float(col.mean()), std=float(col.std()),
                        **dict(zip(("p05", "p50", "p95"), map(float, np.percentile(col, [5, 50, 95])), strict=True)))
    return out
