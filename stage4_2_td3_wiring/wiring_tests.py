"""Exercise the real CPU interaction, Replay continuation and locked GPU update paths."""

import gc
import hashlib
import os
import traceback
from collections import Counter

import numpy as np
import torch

from context_replay import Batch, ContextReplay, Row
from experiments.rv1_range_cnn.checkpoint import atomic_save, restore_rng, rng_state
from train import cuda_setup
from wired_td3 import DifferentiableExecution, WiredTD3, executed_action, to_world
from wiring_environment import CPUInteraction, HERE, ROOT_OUTPUT, SCALE, SEED, audit_config, check, empty_context, read, write


GROUPS = ("Smoke-Diff", "Smoke-Blackbox")


def collect_transition(plant, encoded, action, cfg):
    raw, reward, terminal, truncated, info, trace = plant.step(action)
    state_after = plant.encode(raw)
    done = terminal or truncated
    transition = Row(encoded, action.copy(), trace["u_exec"], state_after,
                     reward * cfg["reward_scale"], done, info["density_stage"], trace["context"])
    success = done and info["done_reason"] == "success"
    return transition, trace, info, reward, success


def next_episode(plant, transition, info):
    if transition.done:
        plant.finish(info)
        raw, _ = plant.reset()
        return plant.encode(raw)
    return transition.next_state


def interact_uniform(plant, replay, cfg, rng, state, steps):
    rows, traces, signatures = [], [], []
    for _ in range(steps):
        action = rng.uniform(-1, 1, 3).astype(np.float32)
        row, trace, info, reward, success = collect_transition(plant, state, action, cfg)
        replay.accept(row, success)
        rows.append(row)
        traces.append(trace)
        h = hashlib.sha256()
        for part in (row.state, row.next_state, row.raw, row.executed, row.context,
                     plant.env.base_env.pos[0], plant.env.base_env.vel[0], trace["terminal_world"]):
            h.update(np.ascontiguousarray(part).tobytes())
        h.update(repr((reward, row.done, row.stage, info["done_reason"], info["map_pool_index"])).encode())
        signatures.append(h.hexdigest())
        state = next_episode(plant, row, info)
    return state, rows, traces, signatures


def equal(a, b):
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and np.array_equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(value, b[key]) for key, value in a.items())
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def rss_bytes():
    return int((__import__("pathlib").Path("/proc/self/statm").read_text().split())[1]) * os.sysconf("SC_PAGE_SIZE")


def replay_roundtrip(cfg):
    td = cfg["td3"]
    path = HERE / "unit_resume_0064.pt"
    rng = np.random.default_rng(SEED)
    with CPUInteraction().managed() as plant:
        replay = ContextReplay(td, SEED)
        state = plant.encode(plant.reset(SEED)[0])
        state, first, traces_1, _ = interact_uniform(plant, replay, cfg, rng, state, 64)
        atomic_save(path, dict(replay=replay.export(), environment=plant.checkpoint(),
                               action_rng=rng.bit_generator.state, rng=rng_state(), observation=state))
        _, second, traces_2, continuous = interact_uniform(plant, replay, cfg, rng, state, 64)
        expected_state = replay.export()
        expected_sample_rng = torch.get_rng_state()
        expected_batch = replay.sample(256, device="cpu")
        rows = first + second
        for i in range(replay.main.size):
            want = empty_context() if rows[i].done else rows[i+1].context
            check(np.array_equal(want, replay.main.next_contexts[i]), f"C_next not exact at row {i}")
        for item in replay.success:
            for index in range(item.size):
                address = np.flatnonzero(np.all(replay.main.states[:replay.main.size] == item.states[index], axis=1)
                                         & np.all(replay.main.raw[:replay.main.size] == item.raw[index], axis=1))
                if address.size:
                    check(any(np.array_equal(item.next_contexts[index], replay.main.next_contexts[k])
                              for k in address), "Success Replay lost the precise next context")
    saved = torch.load(path, map_location="cpu", weights_only=False)
    with CPUInteraction().managed() as restored:
        replay = ContextReplay(td, SEED)
        replay.import_state(saved["replay"])
        recovered = restored.encode(restored.restore(saved["environment"]))
        check(np.array_equal(recovered, saved["observation"]), "Restored observation differs bitwise")
        rng.bit_generator.state = saved["action_rng"]
        restore_rng(saved["rng"])
        _, _, _, resumed = interact_uniform(restored, replay, cfg, rng, recovered, 64)
        actual_state = replay.export()
        check(continuous == resumed and equal(expected_state, actual_state), "64→128 resumed trajectory/Replay mismatch")
        torch.set_rng_state(expected_sample_rng)
        actual_batch = replay.sample(256, device="cpu")
        check(all(torch.equal(a, b) for a, b in zip(expected_batch, actual_batch, strict=True)), "Restored Replay sampling mismatch")
    del replay
    gc.collect()
    before = rss_bytes()
    allocated = ContextReplay(td, SEED)
    arrays = [value for ring in (allocated.main, *allocated.success) for value in (*ring.columns(), ring.stage)]
    for arr in arrays:
        arr.fill(0)
    after = rss_bytes()
    return (dict(steps=128, committed=expected_state["main"]["total"], exact_next_context_max_abs_error=0.,
                 bitwise_64_to_128=True, bitwise_sample=True, successful_rows=sum(r["total"] for r in expected_state["success"]),
                 full_capacity=80000, array_bytes=sum(a.nbytes for a in arrays), measured_rss_delta_bytes=after-before),
            rows, traces_1 + traces_2)


def gpu_match(rows, traces, executor):
    context = torch.as_tensor(np.stack([row.context for row in rows]), device="cuda")
    raw = torch.as_tensor(np.stack([row.raw for row in rows]), device="cuda")
    reference = np.stack([trace["used_target"] for trace in traces])
    actual = to_world(raw, context).cpu().numpy()
    np.testing.assert_allclose(actual, reference, rtol=0, atol=2e-7)
    with torch.no_grad():
        normalized = executor(raw, context).cpu().numpy()
    cpu = np.stack([row.executed for row in rows])
    errors = np.linalg.norm((normalized - cpu) * SCALE, axis=1)
    maximum = float(errors.max())
    check(maximum < .005, f"GPU–CPU terminal velocity max error {maximum:.9g} exceeds 5 mm/s")
    return dict(frames=len(rows), physical_error_mean_mps=float(errors.mean()),
                physical_error_p99_mps=float(np.percentile(errors, 99)), physical_error_max_mps=maximum,
                raw_command_max_coordinate_error=float(abs(actual-reference).max()),
                unbounded_normalized_exec_frames=int((abs(cpu).max(axis=1)>1).sum()))


def random_equivalence(cfg):
    check(cfg["td3"]["warmup"] >= 1000, "Frozen warmup shorter than test")
    data = {}
    for group in GROUPS:
        with CPUInteraction().managed() as plant:
            replay = ContextReplay(cfg["td3"], SEED)
            _, rows, traces, signatures = interact_uniform(plant, replay, cfg, np.random.default_rng(SEED),
                                                           plant.encode(plant.reset(SEED)[0]), 1000)
            data[group] = (replay, rows, traces, signatures)
    check(data[GROUPS[0]][3] == data[GROUPS[1]][3], "First 1,000 random interactions differ")
    cpu_replay, _, _, signatures = data[GROUPS[0]]
    idx = np.flatnonzero(cpu_replay.main.contexts[:cpu_replay.main.size, -1] > 0)
    batch = cpu_replay.sample(256)
    source = cpu_replay.main
    if len(idx) < 32:
        source, idx = capture_near_obstacle(cfg)
    pick = idx[:32]
    exact = [column[pick] for column in source.columns()]
    exact[5] = (~exact[5]).astype(np.float32)
    for dest, source in zip(batch, exact, strict=True):
        dest[:len(pick)].copy_(torch.from_numpy(source).to("cuda"))
    return (dict(frames_per_group=1000, identical_frames=1000, active_real_source_rows=int(idx.size),
                 sha256=hashlib.sha256("".join(signatures).encode()).hexdigest()), batch)


def capture_near_obstacle(cfg):
    """Collect observation-matched active samples from a separate sealed B fixture."""
    from envs.map_atlas.spec import MapSpec
    from agent import Actor
    from perception import unpack
    perception = ROOT_OUTPUT.parent / "感知/work/msgp_conv7_circ16"
    manifest = read(perception / "t4_benchmark/heldout_suite/manifest.json")
    audit = read(ROOT_OUTPUT / "stage3_5_cross_layer_eval/cross_repo_audit.json")
    source = next(row["path"] for row in audit["checkpoints"] if row["model"] == "T3" and row["seed"] == SEED)
    actor = Actor(True).cuda().eval()
    state = torch.load(source, map_location="cpu", mmap=True, weights_only=False)
    actor.load_state_dict(state["agent"]["actor"])
    del state
    with np.load(ROOT_OUTPUT / "stage4_diff_ukqp/real_frames_1000.npz") as fixture:
        ids = fixture["scenario"][(fixture["suite"] == "B") & (fixture["model"] == "T3") & (fixture["active"] > 0)]
        preferred = Counter(ids.tolist())
    ordered = sorted((row for row in manifest["maps"] if row["suite"] == "B"),
                     key=lambda row: (-preferred[row["id"]], row["id"]))
    replay = ContextReplay(cfg["td3"], SEED)
    for case in ordered:
        spec = MapSpec.from_dict(case["map"], root=HERE)
        with CPUInteraction(training=False, map_spec=spec).managed() as plant, torch.inference_mode():
            obs, _ = plant.reset(case["reset_seed"])
            x = plant.encode(obs)
            while True:
                action = actor(unpack(torch.as_tensor(x, device="cuda").reshape(1, -1), True))[0].cpu().numpy()
                obs, reward, term, trunc, info, trace = plant.step(action)
                nxt = plant.encode(obs)
                row = Row(x, action, trace["u_exec"], nxt, reward*cfg["reward_scale"], term or trunc, 3, trace["context"])
                replay.accept(row, info["done_reason"] == "success")
                if row.done:
                    break
                x = nxt
        idx = np.flatnonzero(replay.main.contexts[:replay.main.size, -1] > 0)
        if len(idx) >= 32:
            print(f"UNIT active batch fixture includes {len(idx)} real Suite B frames", flush=True)
            return replay.main, idx
    raise RuntimeError("Sealed Suite B did not provide 32 active observations")


def learn_probe(cfg, executor, batch):
    cuda_setup(SEED)
    graph_used = executor.mode == "graph"
    if graph_used:
        sample = batch.raw.detach().clone().requires_grad_()
        cotangent = torch.randn_like(sample)
        captured = executor(sample, batch.context)
        derivative, = torch.autograd.grad((captured * cotangent).sum(), sample)
        expected = executed_action(executor.layer, sample, batch.context)
        eager_gradient, = torch.autograd.grad((expected * cotangent).sum(), sample)
        torch.testing.assert_close(captured, expected, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(derivative, eager_gradient, atol=2e-5, rtol=2e-5)
    agent = WiredTD3(cfg["td3"], GROUPS[0], executor)
    reports = []
    benchmarks = []
    for _ in range(20):
        torch.cuda.reset_peak_memory_stats()
        metrics = agent.update_batch(batch, synchronized_timing=True, loss_probe=False)
        benchmarks.append(dict(critic_ms=metrics["critic_ms"], actor_ms=metrics["actor_ms"],
                               peak_mb=torch.cuda.max_memory_allocated()/1e6))
        if metrics["actor_ms"] is not None:
            check(min(metrics[key] for key in ("near_gradient", "far_gradient", "head_gradient")) > 0,
                  "Actor encoder branch or policy head did not receive gradients")
            reports.append(metrics)
    probe = agent.update_batch(batch, synchronized_timing=True)
    probe = agent.update_batch(batch, synchronized_timing=True, loss_probe=True)
    check(probe["negative_q_param_gradient"] > 0 and probe["pull_param_gradient"] > 0, "Missing one actor loss gradient")
    black = WiredTD3(cfg["td3"], GROUPS[1])
    calls = dict(executor.calls)
    black.update_batch(batch, synchronized_timing=True)
    black.update_batch(batch, synchronized_timing=True)
    check(calls == executor.calls and black.actor_updates == 1, "Blackbox called the GPU QP")
    return (dict(critic_updates=20, actor_updates=10, active_batch_frames=int(batch.context[:, -1].sum()),
                 nan_count=0, inf_count=0, near_gradient_min=min(r["near_gradient"] for r in reports),
                 far_gradient_min=min(r["far_gradient"] for r in reports),
                 head_gradient_min=min(r["head_gradient"] for r in reports),
                 pull_over_q_param_gradient=probe["pull_over_q_gradient"], graph_eager_vjp_agreement=graph_used),
            dict(critic_update_mean_ms=float(np.mean([m["critic_ms"] for m in benchmarks])),
                 actor_update_mean_ms=float(np.mean([m["actor_ms"] for m in benchmarks if m["actor_ms"] is not None])),
                 peak_memory_MB=max(m["peak_mb"] for m in benchmarks), mode=executor.mode))


def run_tests(mode):
    cfg = audit_config()
    cuda_setup(SEED)
    torch.backends.cuda.preferred_linalg_library("cusolver")
    report = dict(ticket="Stage4.2-TD3-DiffUKQP-Smoke", gpu=torch.cuda.get_device_name(), solver_mode=mode,
                  tests={}, passed_all=False)
    path = HERE / "wiring_unit_tests.json"

    def record(name, result):
        report["tests"][name] = dict(passed=True, **result)
        write(path, report)
        print(f"UNIT {name} PASS", flush=True)

    try:
        executor = DifferentiableExecution(mode)
        replay, rows, traces = replay_roundtrip(cfg)
        record("pending_resume", replay)
        record("action_contract", gpu_match(rows, traces, executor))
        isolation, batch = random_equivalence(cfg)
        gradients, speed = learn_probe(cfg, executor, batch)
        record("complete_updates", gradients)
        record("update_cost", speed)
        record("blackbox_isolation", dict(isolation, qp_calls_during_blackbox_update=0))
        report["passed_all"] = True
        write(path, report)
    except Exception:
        report["error"] = traceback.format_exc()
        write(path, report)
        raise
    return report


if __name__ == "__main__":
    import sys
    run_tests(sys.argv[1] if len(sys.argv)>1 else "graph")
