"""Passive probes on the original Suite D runner and LAT controller."""

from collections import deque
import contextlib
from time import perf_counter_ns
import os

import numpy as np
import pybullet as bullet
import torch

import evaluate_cross_layer as cross
from geometry import RADIUS, extents
from summarize_cross_layer import terminal
from uk_qp_layer import SUBSTEPS, T


def geometry(points, low, high, force=None):
    offset = np.maximum(low-points[:, None], points[:, None]-high)
    signed = np.linalg.norm(np.maximum(offset, 0), axis=2) + np.minimum(offset.max(axis=2), 0)
    idx = signed.argmin(axis=1) if force is None else np.full(len(points), force)
    nearest = np.clip(points, low[idx], high[idx]); direction = nearest-points
    for i in np.flatnonzero(np.linalg.norm(direction, axis=1) == 0):
        distances = np.r_[points[i]-low[idx[i]], high[idx[i]]-points[i]]
        side = distances.argmin()
        direction[i, side%3] = -1 if side < 3 else 1
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    return signed[np.arange(len(points)), idx]-RADIUS, idx, direction


class Tap(cross.EpisodeTap):
    def __init__(self, case, hazard, keep_cloud):
        super().__init__(cross.LAT)
        self.case, self.hazard = case, hazard
        self.names = [x["name"] for x in case["map"]["obstacles"]] + ["ground_plane"]
        low, high = extents(case["map"])
        self.low = np.vstack((low, [-1e4, -1e4, -1e4])); self.high = np.vstack((high, [1e4, 1e4, 0]))
        self.keep_cloud = keep_cloud
        self.clouds = deque(maxlen=24)
        self.frames, self.decisions, self.contacts = [], [], []
        self.last_contact_probe = -1
        self.pending = None

    def install(self, env, t5):
        super().install(env, t5)
        base = env.base_env
        physics, step = base._physics, base.step

        def track_physics(*args):
            self.probe_contacts()
            return physics(*args)

        def track_step(action):
            result = step(action)
            self.probe_contacts()
            return result

        base._physics, base.step = track_physics, track_step
        return env

    def probe_contacts(self):
        base = self.env.base_env
        tick = base.physics_ticks
        if tick <= self.last_contact_probe or tick <= 0 or self.pending is None:
            return
        self.last_contact_probe = tick
        contacts = bullet.getContactPoints(bodyA=int(base.DRONE_IDS[0]), physicsClientId=base.CLIENT)
        mapping = self.mapping
        for c in contacts:
            if c[2] in mapping:
                self.contacts.append(dict(physics_tick=tick, obstacle=mapping[c[2]], point=list(c[6]),
                                          outward_normal=list(c[7]), force_n=float(c[9]), separation_m=float(c[8])))

    def tap_activity(self, qp):
        super().tap_activity(qp)
        original = qp.solve
        cross.require(qp.settings.time_limit == T, "Native QP time limit changed")

        def trace(target, v0, a0, normals, caps, weight):
            plan = original(target, v0, a0, normals, caps, weight)
            d = plan.diagnostic
            solution = None if d["fallback"] else np.asarray(qp.templates[len(caps)].solver.get_solution().x)
            if solution is None:
                horizon = slack = active = None
            else:
                horizon = plan.velocity + T*qp.steps[:, None]*plan.acceleration
                horizon += (qp.vel_map @ solution[:qp.nj]).reshape(qp.h, 3)
                slack = solution[qp.nj:-1]
                rhs = caps + (1-qp.steps[:, None]/qp.h)*np.maximum(normals@v0-caps, 0)
                active = ((rhs + slack - horizon@normals.T <= 1e-7).any(axis=0) | (slack > 1e-7)).tolist()
            self.pending.update(solver_target=target.tolist(), v0=v0.tolist(), a0=a0.tolist(),
                                v_1=plan.sample(SUBSTEPS)[0].tolist(), v_H=None if horizon is None else horizon[-1].tolist(),
                                j_0=plan.jerk.tolist(), M=len(caps), normals=normals.tolist(), b=caps.tolist(),
                                slack=slack.tolist() if slack is not None else None, active=active,
                                xi_max=d["max_xi"], zeta=d["max_zeta"], status=d["status"], fallback=d["fallback"], residual=d["residual"])
            return plan
        qp.solve = trace

    def tap_observation(self, env):
        super().tap_observation(env)
        reset, step = env.reset, env.step

        def traced_reset(*args, **kwargs):
            result = reset(*args, **kwargs)
            self.mapping = cross.D_RUNNER.identifiers(env, self.case)
            self.initial_position = env.base_env.pos[0].copy()
            return result

        def traced_step(action):
            from experiments.direct_velocity_full_v1.contracts import normalized_action_to_world, yaw_from_quaternion
            base = env.base_env
            scan = env.lidar.cache
            dec = dict(step=len(self.decisions), physics_tick=base.physics_ticks, p=base.pos[0].tolist(),
                       v_actual=base.vel[0].tolist(), rpy=base.rpy[0].tolist(), a_raw=self.raw.tolist(),
                       a_projected=np.asarray(action).tolist(), v_RL=normalized_action_to_world(action, yaw_from_quaternion(base.quat[0])).tolist())
            self.pending = dec
            result = step(action)
            self.pending = None
            self.decisions.append(dec)
            self.record_frames(env.last_ticks, scan, dec)
            return result
        env.reset, env.step = traced_reset, traced_step

    def record_frames(self, ticks, scan, dec):
        pos = np.asarray([t["position"] for t in ticks])
        distance, idx, direction = geometry(pos, self.low, self.high)
        hit = scan.hit_mask.ravel()
        points = scan.raw_hit_world.reshape(-1, 3)[hit]
        bodies = scan.hit_body.ravel()[hit]
        occupied = scan.range_m.ravel()[hit] <= self.exits[hit]+1e-6
        n = np.asarray(dec["normals"]).reshape(-1, 3)
        names = {name: key for key, name in self.mapping.items()}
        cos30, cos35 = np.cos(np.deg2rad([30, 35]))

        def evidence(i, name, normal):
            selected = bodies == names[name]
            ray = points[selected]-scan.origin_world
            in_cone = (ray @ normal) >= cos30*np.linalg.norm(ray, axis=1)
            return [bool(in_cone.any()), bool((in_cone & occupied[selected]).any()),
                    bool((n@normal > cos30).any()), bool((n@normal > cos35).any())]

        if self.hazard is not None:
            hd, _, hn = geometry(pos, self.low, self.high, self.names.index(self.hazard))
        if self.keep_cloud:
            # Preserve the latest raw hits, with hit object provenance, for collision slices.
            self.clouds.append(dict(step=dec["step"], xyz=points.tolist(), body=[self.mapping.get(int(b), "other") for b in bodies]))
        for i, tick in enumerate(ticks):
            name = self.names[idx[i]]
            number = tick["physics_tick"]
            contacts = [entry for entry in self.contacts[-24:] if number-2 < entry["physics_tick"] <= number]
            ref = self.references[len(self.frames)]
            self.frames.append(dict(physics_tick=number, decision=dec["step"], p=tick["position"], rpy=tick["rpy"],
                                    v_actual=tick["velocity"], v_ref=ref, v_applied=tick["command_world"],
                                    has_contact=bool(contacts), d_gt_min=float(distance[i]), n_gt=direction[i].tolist(),
                                    nearest_obstacle=name, coverage=evidence(i, name, direction[i]),
                                    hazard_distance=float(hd[i]) if self.hazard else None,
                                    hazard_direction=hn[i].tolist() if self.hazard else None,
                                    hazard_coverage=evidence(i, self.hazard, hn[i]) if self.hazard else None))


def replay(case, entry, policy, expected, hazard, keep_cloud, folder):
    actor, builder, contract = policy
    runner, abc = cross.D_RUNNER, cross.ABC
    tap = Tap(case, hazard, keep_cloud)
    tap.exits = builder.exits.detach().cpu().numpy()
    abc.base.agent, abc.base.contract = actor, contract
    abc.base.builder = lambda obs: tap.build(builder, obs)
    make = runner.make_env

    def hook(_module, _input, output):
        tap.raw = output.detach().cpu().numpy().reshape(3).copy()

    observer = actor.actor.register_forward_hook(hook)
    try:
        with (open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet), torch.inference_mode(),
              cross.bind_attribute(runner, "make_env", lambda *args: tap.install(make(*args), False)),
              cross.bind_attribute(runner, "replace_json", lambda *_: None)):
            nav = runner.evaluate_case(case, folder / "_unwritten", entry, cross.MANIFEST_D["fingerprint"])
    finally:
        observer.remove()
    nav.pop("trace")
    metrics = tap.results()
    matched = None
    if expected is not None:
        old = expected["execution"]
        matched = (nav["terminal"] == terminal(expected) and metrics["controller_ticks"] == old["controller_ticks"]
                   and metrics["decisions"] == old["decisions"])
        cross.require(matched, f"Archive mismatch {entry['id']} {case['id']}: "
                      f"{nav['terminal']}/{metrics['controller_ticks']}/{metrics['decisions']} vs "
                      f"{terminal(expected)}/{old['controller_ticks']}/{old['decisions']}; statuses={metrics['solver_statuses']}")
        cross.require(np.isclose(metrics["jerk_squared_sum"], old["jerk_squared_sum"], rtol=1e-8, atol=1e-7),
                      f"Archive Jerk mismatch {entry['id']} {case['id']}")
    accelerations = np.diff(np.asarray(tap.velocity), axis=0, prepend=[tap.initial_velocity])*120
    jerks = np.diff(accelerations, axis=0)*120
    for i, frame in enumerate(tap.frames):
        frame["a_actual"] = accelerations[i].tolist()
        frame["j_actual_norm"] = float(np.linalg.norm(jerks[i-1])) if i else None
    return dict(navigation=nav, execution=metrics, verified_archive=matched, initial_position=tap.initial_position.tolist(),
                initial_velocity=tap.initial_velocity.tolist(), hazard=hazard, frames=tap.frames, decisions=tap.decisions,
                contacts=tap.contacts, tail_point_cloud=list(tap.clouds))
