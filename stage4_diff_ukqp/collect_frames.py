"""Capture exact QP inputs and Clarabel primal solutions from frozen Seed43 rollouts."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path

import numpy as np

import evaluate_cross_layer as stage
from uk_qp_v2_layer import Parameters, V2QP

HERE = Path(__file__).resolve().parent
K = 36
T = 1 / 15
SEED = 43


class Capture(stage.EpisodeTap):
    def __init__(self, chain):
        super().__init__(chain)
        self.frames = []

    def tap_activity(self, layer):
        super().tap_activity(layer)
        solve = layer.solve

        def capture(target, v0, a0, normals, caps, weight):
            plan = solve(target, v0, a0, normals, caps, weight)
            if plan.diagnostic["fallback"] or not np.array_equal(self.command, target):
                return plan
            m = len(caps)
            if m > K:
                raise ValueError(f"Cannot represent {m} halfspaces in {K} slots")
            x = np.asarray(layer.templates[m].solver.get_solution().x)
            a = plan.acceleration + (layer.acc_map @ x[:12]).reshape(4, 3)
            v = v0 + T * layer.steps[:, None] * plan.acceleration + (layer.vel_map @ x[:12]).reshape(4, 3)
            gap = caps + (1 - layer.steps[:, None] / 4) * np.maximum(normals @ v0 - caps, 0)
            active = np.any(gap + x[12:12+m] - v @ normals.T < 1e-5, axis=0)
            env = self.env
            self.frames.append(dict(
                v_RL=np.array(target), v_0=np.array(v0), a_0=np.array(a0),
                N_pad=np.pad(normals, ((0, K - m), (0, 0))), b_pad=np.pad(caps, (0, K - m)),
                mask=np.arange(K) < m, M_raw=m, j_star=x[:12], a_star=a, v_star=v,
                xi_star=np.pad(x[12:12 + m], (0, K - m)), zeta_star=x[-1],
                solve_ms=plan.diagnostic["elapsed_ms"], frame=env.upper_tick,
                position=env.base_env.pos[0].copy(), speed=float(np.linalg.norm(env.base_env.vel[0])),
                active=int(active.sum()), braking_margin_m=float(np.min(gap - normals @ target, initial=0.)),
            ))
            return plan

        layer.solve = capture

    def results(self):
        results = super().results()
        global CAPTURED
        CAPTURED = self.frames
        return results


def collect(task):
    model, suite, case = task
    folder = HERE / "collect_cache" / model
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{case['id']}.npz"
    if not path.exists():
        scratch = path.with_suffix(".json.gz")
        entry = stage.ENTRIES[model, SEED]["entry"]
        with stage.bind_attribute(stage, "episode_path", lambda *_: scratch):
            stage.rollout((model, SEED, stage.LAT, suite, case, entry, "stage4_cpu_capture"))
        captured = CAPTURED
        if not captured:
            raise RuntimeError(f"No usable QP frames in {model}/{case['id']}")
        metadata = dict(model=model, suite=suite, scenario=case["id"], seed=SEED)
        np.savez_compressed(path, **{name: np.stack([row[name] for row in captured]) for name in captured[0]},
                            **{key: np.repeat(value, len(captured)) for key, value in metadata.items()})
        scratch.unlink(missing_ok=True)
    return path


def select_cases(model, suite, count, kind):
    cases = stage.CASES[suite]
    keyed = []
    for case in cases:
        existing = stage.load_episode(stage.episode_path(model, SEED, stage.LAT, suite, case))
        execution, nav = existing["execution"], existing["navigation"]
        m = np.asarray(execution["halfspaces"])
        if kind == "closed":
            score = (m.max(), np.count_nonzero(m >= 10))
        elif kind == "opening":
            score = (not nav.get("passed", nav.get("milestone", {}).get("through_window")),
                     nav.get("stalled_windows", nav.get("stall_windows", 0)), np.count_nonzero(m))
        elif kind == "clear":
            score = (np.count_nonzero(m == 0),)
        else:
            score = (np.count_nonzero(m),)
        keyed.append((score, case["id"], case))
    return [(model, suite, item[2]) for item in sorted(keyed, reverse=True)[:count]]


def choose(data, eligible, score, count, rng, used):
    candidates = np.flatnonzero(eligible & ~used)
    if len(candidates) < count:
        raise RuntimeError(f"Sample stratum has {len(candidates)} candidates; requires {count}")
    if score is None:
        keys = rng.choice(candidates, count, replace=False)
    else:
        ranked = candidates[np.argsort(score[candidates] + rng.uniform(0, 1e-7, len(candidates)))]
        pool = ranked[-min(len(ranked), count * 4):]
        keys = rng.choice(pool, count, replace=False)
    used[keys] = True
    return keys


def sample(paths):
    groups = []
    for path in paths:
        with np.load(path) as saved:
            groups.append({name: saved[name] for name in saved.files})
    data = {name: np.concatenate([group[name] for group in groups]) for name in groups[0]}
    model, suite, m, active = (data[key] for key in ("model", "suite", "M_raw", "active"))
    rng = np.random.default_rng(41043)
    used = np.zeros(len(m), dtype=bool)
    buckets = []
    score = 5 * active - data["speed"] - data["braking_margin_m"]
    for label in ("A_aperture", "D2"):
        buckets.append(("opening", choose(data, (model == "T3") & (suite == label) & (active > 0),
                                          score, 100, rng, used)))
    for label in ("D3", "D4"):
        catch = (model == "T5") & (suite == label) & (m >= 10)
        mandatory = []
        for count in np.unique(m[catch]):
            mandatory.extend(choose(data, catch & (m == count), score, 1, rng, used))
        indices = choose(data, catch, score + m * .1, 100 - len(mandatory), rng, used)
        buckets.append(("closed_high_M", np.r_[np.asarray(mandatory, dtype=int), indices]))
    buckets.append(("dense_B", choose(data, (suite == "B") & (active > 0), score, 200, rng, used)))
    near_envelope = (np.linalg.norm(data["v_0"][:, :2], axis=1) >= .799) | (abs(data["v_0"][:, 2]) >= .299)
    buckets.append(("near_obstacle", choose(data, (m > 0) & near_envelope, None, 20, rng, used)))
    buckets.append(("near_obstacle", choose(data, (m > 0) & (active > 0), None, 180, rng, used)))
    buckets.append(("clear_cruise", choose(data, m == 0, data["speed"], 200, rng, used)))
    chosen = np.concatenate([indices for _, indices in buckets])
    labels = np.concatenate([np.repeat(label, len(indices)) for label, indices in buckets])
    out = HERE / "real_frames_1000.npz"
    temp = out.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **{key: value[chosen] for key, value in data.items()}, stratum=labels)
    temp.replace(out)
    return dict(path=out.name, sha256=stage.sha(out), strata=Counter(labels.tolist()),
                suites=Counter(suite[chosen].tolist()), all_M=sorted(set(m[chosen].tolist())),
                closed_high_M=sorted(set(m[chosen][labels == "closed_high_M"].tolist())),
                model_seed=SEED, raw_candidate_frames=len(m), replayed_episodes=len(paths),
                selection="Ranked by halfspace activity and low speed, with seeded sampling and coverage across observed high-M counts.")


def main():
    setup = {}
    stage.setup(setup)
    reference = V2QP(Parameters(4, 2.2, 12., .08))
    from inspect import getsourcefile
    from decoupled_execution import DecoupledExecution

    paths = [Path(getsourcefile(cls)) for cls in (V2QP, DecoupledExecution)]
    audit = dict(
        ticket="Stage4.1-Diff-UK-QP-Bench", training_steps=0, source_hashes={str(p): stage.sha(p) for p in paths},
        stage35_binding=setup["binding"], H=4, T=T, K=K, G_a=reference.acc_map.tolist(),
        G_v=reference.vel_map.tolist(), A_eff=2.2, J_eff=12., V_xy_max=.8, V_z_max=.3,
        gamma=[.25, .25, .25, .5], lambda_a_term=.40 * (.8 / 2.2)**2,
        lambda_a_path=.10 * (.8 / 2.2)**2, lambda_j=.08 * (.8 / 12.)**2,
        rho_1=40., rho_2=400., rho_v1=100., rho_v2=1000.,
        free_acceleration="a0 clipped to L2 radius 2.2 before replication across the horizon",
        free_velocity="v0 + m * T * a0_clipped, m=1..4",
        cbf="b_i + (1 - m/4) * max(n_i dot v0 - b_i, 0), m=1..4",
        acceleration_coefficients="T * 1[c < m], c=0..3",
        velocity_coefficients="T**2 * max(m - c - 0.5, 0), c=0..3",
        state="One safety slack per halfspace shared across four stages; one speed slack across both axes and all stages.",
    )
    audit_path = HERE / "contract_audit.json"
    fixture_path = HERE / "real_frames_1000.npz"
    if fixture_path.exists():
        frozen = stage.read(audit_path)
        stage.require(frozen["source_hashes"] == audit["source_hashes"]
                      and frozen["stage35_binding"] == audit["stage35_binding"]
                      and frozen["fixture"]["sha256"] == stage.sha(fixture_path),
                      "Existing fixed fixture does not match audited fingerprints")
        with np.load(fixture_path) as data:
            stage.require(len(data["v_RL"]) == 1000, "Bad existing frame fixture")
        print(f"Reused validated fixture {frozen['fixture']['sha256']}", flush=True)
        return
    stage.save(audit_path, audit)
    stage.EpisodeTap = Capture
    stage.POLICIES = {(m, SEED): stage.load_policy(m, SEED, stage.ENTRIES[m, SEED]["entry"])
                      for m in stage.MODELS}
    tasks = [
        *select_cases("T3", "A_aperture", 8, "opening"), *select_cases("T3", "D2", 8, "opening"),
        *select_cases("T5", "D3", 8, "closed"), *select_cases("T5", "D4", 8, "closed"),
        *select_cases("T3", "B", 4, "near"), *select_cases("T5", "B", 4, "near"),
        *select_cases("RV1", "A_forest", 4, "clear"), *select_cases("T3", "C", 4, "near"),
    ]
    print(f"Capturing CPU Clarabel inputs from {len(tasks)} selected Seed43 cases.", flush=True)
    with ProcessPoolExecutor(9, mp_context=multiprocessing.get_context("fork")) as pool:
        files = list(pool.map(collect, tasks))
    audit["fixture"] = sample(files)
    stage.save(audit_path, audit)
    print(audit["fixture"], flush=True)


if __name__ == "__main__":
    main()
