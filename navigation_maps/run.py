"""Headless physical map commissioning. A privileged waypoint pilot, never RL."""
import argparse
import contextlib
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pybullet as p

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src/perception_runtime"))
from envs.map_atlas import MapRuntime, MapSpec
from envs.map_atlas.navigation3d import signed_clearance
from envs.forest import core
from experiments.direct_velocity_full_v1.contracts import yaw_rotation, yaw_from_quaternion
from experiments.rv1_range_cnn.environment import RangeImageEnv

RADIUS = .062
MARGIN = .10


class MineRuntime(MapRuntime):
    """Static concave interiors and distance queries, scoped to G1 resets."""
    def create_bodies(self, *, client_id):
        self.cid = client_id
        bodies = super().create_bodies(client_id=client_id)
        shape = p.createCollisionShape(p.GEOM_SPHERE, radius=RADIUS, physicsClientId=client_id)
        self.ball = p.createMultiBody(0, shape, basePosition=[0, 0, -10], physicsClientId=client_id)
        p.setCollisionFilterGroupMask(self.ball, -1, 0, 0, physicsClientId=client_id)
        return bodies

    @staticmethod
    def _create_body(obstacle, *, client_id, box_triangles=False):
        if obstacle.kind != "mesh":
            return MapRuntime._create_body(obstacle, client_id=client_id)
        props = dict(fileName=obstacle.mesh_path, meshScale=obstacle.mesh_scale,
                     physicsClientId=client_id)
        collision = p.createCollisionShape(p.GEOM_MESH, flags=p.GEOM_FORCE_CONCAVE_TRIMESH, **props)
        visual = p.createVisualShape(p.GEOM_MESH, rgbaColor=obstacle.color, **props)
        return p.createMultiBody(0, collision, visual, basePosition=obstacle.position,
                                 physicsClientId=client_id)

    def distance(self, position):
        p.resetBasePositionAndOrientation(self.ball, position, [0, 0, 0, 1], physicsClientId=self.cid)
        distances = (c[8] for b in self.body_ids for c in
                     p.getClosestPoints(self.ball, b, 1.5, physicsClientId=self.cid))
        return min(distances, default=1.5) + RADIUS

    def nearest_clearance(self, *, position, drone_radius, drone_height):
        return self.distance(position) - np.hypot(drone_radius, drone_height/2)


def load_case(path):
    data = json.loads(path.read_text())
    spec = MapSpec.from_dict(data["map"], root=path.parent)
    route = np.asarray(data["qa_waypoints"], float)
    if (route.ndim != 2 or route.shape[1] != 3 or len(route) < 2 or
            not np.isfinite(route).all() or not np.allclose(route[0], spec.start_pos) or
            not np.allclose(route[-1], spec.target_pos)):
        raise ValueError("Invalid QA route")
    return data, spec, route


@contextlib.contextmanager
def open_case(spec):
    # One simulation per process. Do not change the frozen runtime on disk.
    scope = patch.object(core, "MapRuntime", MineRuntime) if spec.uses_uncertified_mesh else contextlib.nullcontext()
    with scope:
        env = RangeImageEnv(map_spec=spec)
        try:
            yield env
        finally:
            env.close()


def distances(runtime, points):
    if isinstance(runtime, MineRuntime):
        return np.array([runtime.distance(pt) for pt in points])
    return signed_clearance(runtime.spec, np.asarray(points))


def certify(runtime, route):
    # A distance function is 1-Lipschitz. Subtract half a sampling interval.
    samples = np.concatenate([np.linspace(a, b, 1+math.ceil(np.linalg.norm(b-a)/.04))
                              for a, b in zip(route, route[1:])])
    margin = float(distances(runtime, samples).min()) - .02 - RADIUS
    if not np.isfinite(margin) or margin < MARGIN:
        raise ValueError(f"Reference route clearance too small: {margin:.4f}")
    return margin


def check_scan(env, obs):
    if (obs["range_m"].shape != (32, 128) or not obs["scanned_mask"].all()
            or not np.isfinite(obs["range_m"]).all() or not obs["hit_mask"].any()
            or obs["range_m"].max() > 8.001 or obs["range_m"].min() < .079):
        raise ValueError("Unexpected LiDAR return")
    if np.any(env.lidar.cache.hit_type == 1):
        raise ValueError("Self hit")


def check_scene(env, data):
    b = env.base_env
    rt = b._map_runtime
    if len(b._tree_ids) != len(rt.spec.obstacles) or b._checkCollision():
        raise ValueError("Missing geometry or initial contact")
    if not np.any(env.lidar.cache.hit_type == 3):
        raise ValueError("No map returns")
    post = 0
    if rt.spec.scenario == "F1" and data["variant"] != "empty":
        post = int((env.lidar.cache.hit_body == b._tree_ids[-1]).sum())
        if (post > 0) != (data["variant"] == "visible"):
            raise ValueError(f"Wrong initial post visibility: {post} rays")
    if isinstance(rt, MineRuntime):
        if np.count_nonzero(env.lidar.cache.hit_body == b._tree_ids[0]) < 100:
            raise ValueError("Missing tunnel returns")
        if rt.distance(np.asarray(rt.spec.start_pos)) > 1.5:
            raise ValueError("Check mine normals/registration")
    return post


def pilot(pos, target, quat):
    delta = target - pos
    # Direction-preserving command, slow down near a waypoint.
    vel = delta / max(1., np.linalg.norm(delta[:2])/.67, abs(delta[2])/.265)
    return (yaw_rotation(yaw_from_quaternion(quat)).T @ vel) / [.8, .8, .3]


def run(path, out, geometry_only=False):
    data, spec, route = load_case(path)
    with open_case(spec) as env:
        obs, _ = env.reset(seed=data["seed"])
        b = env.base_env
        check_scan(env, obs)
        post = check_scene(env, data)
        clear = certify(b._map_runtime, route)
        row = dict(case=spec.map_id, objects=len(b._tree_ids), initial_post_hits=post,
                   qa_clearance_m=round(clear, 4), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        if geometry_only:
            return dict(row, result="geometry_ok")
        i = 1
        trace = [np.r_[0, b.pos[0], b.vel[0]]]
        seen = False
        for _ in range(751):
            pos = b.pos[0]
            if i < len(route)-1 and np.linalg.norm(pos-route[i]) < .145:
                i += 1
            obs, _, term, trunc, info = env.step(pilot(pos, route[i], b.quat[0]))
            check_scan(env, obs)
            if spec.scenario == "F1" and data["variant"] == "hidden":
                seen |= bool(np.any(env.lidar.cache.hit_body == b._tree_ids[-1]))
            trace.extend([[t["physics_tick"]/240, *t["position"], *t["velocity"]]
                          for t in env.last_ticks])
            if term or trunc:
                break
        else:
            raise RuntimeError("Time limit not enforced")
        track = np.asarray(trace)
        if not np.isfinite(track).all():
            raise ValueError("Non-finite state")
        gaps = distances(b._map_runtime, track[:, 1:4]) - RADIUS
        np.savez_compressed(out/(spec.map_id+".npz"), t_xyz_vxyz=track, clearance=gaps)
        status = "collision" if b._checkCollision() else info["done_reason"]
        if data["variant"] == "hidden" and not seen:
            status = "post_not_revealed"
        return dict(row, result=status, time_s=round(track[-1, 0], 4),
                    final_error_m=round(float(np.linalg.norm(track[-1, 1:4]-route[-1])), 4),
                    min_clearance_m=round(float(gaps.min()), 4),
                    scans=env.lidar.scan_count, control_ticks=len(trace)-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("maps", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--match", default="*")
    ap.add_argument("--geometry-only", action="store_true")
    args = ap.parse_args()
    paths = sorted(args.maps.glob(args.match+".json"))
    if not paths:
        ap.error("No maps matched")
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    with (args.output/"summary.csv").open("w", newline="") as stream:
        writer = None
        for path in paths:
            print(path.stem, flush=True)
            with contextlib.redirect_stdout(sys.stderr):
                row = run(path, args.output, args.geometry_only)
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            results.append(row)
    passed = sum(r["result"] in ("success", "geometry_ok") for r in results)
    print(f"{passed}/{len(results)} passed")
    if passed != len(results):
        sys.exit(1)


if __name__ == "__main__":
    main()
