"""Gate the formal launch on physical calibration and four executable checks."""

import os
import traceback
from types import SimpleNamespace

import numpy as np
import torch

from agent import Actor
from context_replay import Batch, Row
from envs.map_atlas.spec import MapSpec
from experiments.rv1_range_cnn.checkpoint import atomic_save, restore_rng, rng_state
from perception import unpack
from run_smoke import now
from t5_wiring import (HERE, PERCEPTION, PREFLIGHT, ROOT, TICKET, T5Agent, T5Interaction, T5Replay,
                       calibration, enable_dynamic, scores)
from train import cuda_setup
from wired_td3 import DifferentiableExecution, WiredTD3
from wiring_environment import audit_config, empty_context, read, write
from wiring_tests import GROUPS, equal, interact_uniform


def smoothing():
    with T5Interaction(device="cpu").managed() as plant:
        plant.reset(43)
        ray_fixture = plant.env.lidar.cache
        config = ray_fixture.config
        world_rays = ray_fixture.directions_world.reshape(-1, 3)
        steps = np.arange(0, 91) / 15
        reports = []
        ground_level = []
        for name, x_limit, z_start, z_speed in (
            ("near obstacle level", 2.8, .60, 0.),
            ("near obstacle descending", 2.8, .90, -.3),
            ("clear level", None, .60, 0.),
            ("clear descending", None, .90, -.3),
        ):
            values = []
            for t in steps:
                # A continuous descent to the floor margin avoids an instantaneous velocity reset.
                descent = np.tanh(abs(z_speed)*t/(z_start-.25))
                z = z_start - (z_start-.25)*descent
                vz = z_speed * (1. - descent**2)
                x = 2.55 * np.tanh(.8*t/2.55)
                vx = .8 * (1. - (x/2.55)**2)
                origin = np.array([x, 0., z + config.origin_height_m])
                floor = np.full(4096, np.inf)
                np.divide(-origin[2], world_rays[:, 2], out=floor, where=world_rays[:, 2] < 0.)
                wall = np.full(4096, np.inf)
                if x_limit is not None:
                    np.divide(x_limit-x, world_rays[:, 0], out=wall, where=world_rays[:, 0] > 0.)
                ranges = np.minimum(floor, wall)
                hit = ranges <= 8.
                ranges = np.minimum(ranges, 8.)
                scan = SimpleNamespace(directions_world=world_rays, range_m=ranges, hit_mask=hit,
                                       scanned_mask=np.ones(4096, dtype=bool), origin_world=origin,
                                       raw_hit_world=origin + ranges[:, None]*world_rays, config=config)
                result = scores(scan, np.eye(3), np.array([vx, 0., vz]), np.array([5.-x, 0., .65-z]))
                assert np.isfinite(list(result.values())).all()
                assert .25 <= result["alpha_t"] <= .75 and 0. < result["s_t"] <= 1.
                if vz == 0:
                    ground_level.append(result["u_kin_ground"])
                values.append(result)
            jumps = {field: float(np.max(np.abs(np.diff([row[field] for row in values]))))
                     for field in ("alpha_t", "s_t")}
            reports.append(dict(trajectory=name, frames=len(values), max_increment=jumps,
                                ground_max=max(row["u_kin_ground"] for row in values)))
        assert all(value == 0. for value in ground_level), "Level flight ground risk changed"
        assert all(max(row["max_increment"].values()) <= .05 for row in reports), reports
        assert all(row["ground_max"] > 0 for row in reports if "descending" in row["trajectory"])
        return dict(trajectories=reports, zero_ground_frames=len(ground_level), rays_per_frame=4096,
                    timestep_s=1/15, geometry="Frozen LiDAR beam pattern, ray intersections with floor and vertical plane")


def pending(cfg):
    td = cfg["td3"]
    path = HERE / ".tmp/unit_resume_0064.pt"
    rng = np.random.default_rng(43)
    with T5Interaction(device="cpu").managed() as plant:
        replay = T5Replay(td, 43)
        state = plant.encode(plant.reset(43)[0])
        state, first, _, _ = interact_uniform(plant, replay, cfg, rng, state, 64)
        atomic_save(path, dict(replay=replay.export(), environment=plant.checkpoint(),
                               action_rng=rng.bit_generator.state, rng=rng_state(), observation=state))
        _, second, _, continuous = interact_uniform(plant, replay, cfg, rng, state, 64)
        rows = first + second
        expected_state = replay.export()
        expected_sample_rng = torch.get_rng_state()
        expected_batch = replay.sample(256, device="cpu")
        main = replay.main
        for index in range(main.size):
            row = rows[index]
            want = empty_context() if row.done else rows[index+1].context
            assert np.array_equal(main.contexts[index], row.context)
            assert np.array_equal(main.next_contexts[index], want)
            assert np.array_equal(main.states[index, -6:], row.state[-6:])
            want_mod = row.next_state[-6:] if row.done else rows[index+1].state[-6:]
            assert np.array_equal(main.next_states[index, -6:], want_mod)
        success_rows = 0
        for ring in replay.success:
            for index in range(ring.size):
                matches = np.flatnonzero(np.all(main.states[:main.size] == ring.states[index], axis=1)
                                         & np.all(main.raw[:main.size] == ring.raw[index], axis=1))
                assert any(all(np.array_equal(a[k], b[index])
                               for a, b in zip(main.columns(), ring.columns(), strict=True)) for k in matches)
                success_rows += 1
        assert success_rows > 0, "The fixture did not exercise success Replay"
        assert main.states.dtype == main.next_states.dtype == np.dtype("float32")
    saved = torch.load(path, map_location="cpu", weights_only=False)
    with T5Interaction(device="cpu").managed() as plant:
        replay = T5Replay(td, 43)
        replay.import_state(saved["replay"])
        recovered = plant.encode(plant.restore(saved["environment"]))
        assert np.array_equal(recovered, saved["observation"])
        rng.bit_generator.state = saved["action_rng"]
        restore_rng(saved["rng"])
        _, _, _, resumed = interact_uniform(plant, replay, cfg, rng, recovered, 64)
        assert continuous == resumed and equal(expected_state, replay.export())
        torch.set_rng_state(expected_sample_rng)
        batch = replay.sample(256, device="cpu")
        assert all(torch.equal(a, b) for a, b in zip(expected_batch, batch, strict=True))
    return dict(frames=128, committed=main.size, successful_rows=success_rows,
                main_capacity=main.capacity, success_capacity=sum(ring.capacity for ring in replay.success),
                dtype="float32", max_abs_mod_next_error=0., max_abs_context_next_error=0.,
                bitwise_64_to_128=True, bitwise_sample=True)


def fixture(cfg):
    manifest = read(PERCEPTION / "t4_benchmark/heldout_suite/manifest.json")
    audit = read(ROOT / "stage3_5_cross_layer_eval/cross_repo_audit.json")
    path = next(row["path"] for row in audit["checkpoints"] if row["model"] == "T3" and row["seed"] == 43)
    actor = Actor(True).cuda().eval()
    checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    actor.load_state_dict(checkpoint["agent"]["actor"])
    del checkpoint
    with np.load(ROOT / "stage4_diff_ukqp/real_frames_1000.npz") as frames:
        chosen = frames["scenario"][(frames["suite"] == "B") & (frames["model"] == "T3") & (frames["active"] > 0)]
    cases = sorted((row for row in manifest["maps"] if row["suite"] == "B"),
                   key=lambda row: (-int(np.count_nonzero(chosen == row["id"])), row["id"]))
    replay = T5Replay(cfg["td3"], 43)
    seen = []
    for case in cases:
        seen.append(case["id"])
        spec = MapSpec.from_dict(case["map"], root=HERE)
        with T5Interaction(training=False, map_spec=spec).managed() as plant, torch.inference_mode():
            state = plant.encode(plant.reset(case["reset_seed"])[0])
            while True:
                x = torch.as_tensor(state[:-6], device="cuda").reshape(1, -1)
                action = actor(unpack(x, True))[0].cpu().numpy()
                obs, reward, term, trunc, info, trace = plant.step(action)
                row = Row(state, action, trace["u_exec"], plant.encode(obs), reward*cfg["reward_scale"],
                          term or trunc, 3, trace["context"])
                success = row.done and info["done_reason"] == "success"
                replay.accept(row, success)
                if row.done:
                    break
                state = row.next_state
        main = replay.main
        active = np.flatnonzero(main.contexts[:main.size, -1] > 0)
        if len(active) >= 32 and main.size >= 256:
            pool = np.setdiff1d(np.arange(main.size), active[:32])
            indices = np.r_[active[:32], pool[:224]]
            columns = [a[indices] for a in main.columns()]
            columns[5] = (~columns[5]).astype(np.float32)
            return Batch(*(torch.as_tensor(a, device="cuda") for a in columns)), seen
    raise RuntimeError("No real Suite B batch with 32 active constraint frames")


def equivalent(cfg, batch):
    static = WiredTD3(cfg["td3"], GROUPS[1])
    actor, critic = static.actor, static.critic
    t3_input = unpack(batch.state[:, :-6], True)
    neutral = batch.state[:, -6:].clone()
    neutral[:, 4:] = torch.tensor([.5, 1.], device="cuda")
    with torch.no_grad():
        before = (actor(t3_input), *critic(t3_input, batch.executed))
        enable_dynamic(actor, critic)
        t5_input = (*t3_input, neutral)
        after = (actor(t5_input), *critic(t5_input, batch.executed))
    assert all(torch.equal(a.view(torch.int32), b.view(torch.int32)) for a, b in zip(before, after, strict=True))
    return dict(batch=len(neutral), bitwise_outputs=["actor", "critic_q1", "critic_q2"], alpha=.5, scale=1.)


def updates(cfg, batch, seen):
    executor = DifferentiableExecution("graph")
    routing = []

    def traced_executor(intent, context):
        training = torch.is_grad_enabled() and intent.requires_grad
        expected = batch.context if training else batch.next_context
        assert torch.equal(context, expected)
        output = executor(intent, context)
        assert bool(torch.isfinite(output).all())
        routing.append((training, output.detach().clone()))
        return output

    agent = T5Agent(cfg["td3"], GROUPS[0], traced_executor)
    calls = dict(actor=0, actor_target=0, critic=0, critic_target=0)

    def validate(name, expected):
        def hook(module, args):
            assert torch.equal(args[0][-1], expected)
            if name == "actor_target" or name == "critic_target":
                assert not torch.is_grad_enabled()
            if name == "critic_target":
                assert torch.equal(args[1], routing[-1][1]) and not routing[-1][0]
            if name == "critic":
                assert torch.equal(args[1], batch.executed)
            calls[name] += 1
        return hook

    for name in calls:
        getattr(agent, name).register_forward_pre_hook(
            validate(name, batch.next_state[:, -6:] if name.endswith("_target") else batch.state[:, -6:]))
    q1_calls = []
    q1 = agent.critic.Q1

    def traced_q1(obs, action):
        assert torch.equal(obs[-1], batch.state[:, -6:])
        assert routing[-1][0] and torch.equal(action, routing[-1][1]) and action.requires_grad
        q1_calls.append(True)
        return q1(obs, action)

    agent.critic.Q1 = traced_q1
    gradient_names = ("near_gradient", "far_gradient", "head_gradient")
    gradients = []
    timings = []
    for turn in range(20):
        record = agent.update_batch(batch, synchronized_timing=True, loss_probe=turn == 19)
        timings.append(record["critic_ms"])
        if record["actor_ms"] is not None:
            assert min(record[key] for key in gradient_names) > 0
            gradients.append(record)
    assert calls == dict(actor=10, actor_target=20, critic=20, critic_target=20) and len(q1_calls) == 10
    assert executor.calls == dict(inference=20, training=10) and set(executor.graphs) == {True, False}
    return dict(critic_updates=20, actor_updates=10, forward_calls=calls, actor_q1_calls=len(q1_calls),
                qp_calls=executor.calls, cuda_graph=True, nan_count=0, inf_count=0, cases=seen,
                active_batch_frames=int(batch.context[:, -1].sum()), critic_ms_mean=float(np.mean(timings)),
                actor_ms_mean=float(np.mean([m["actor_ms"] for m in gradients])),
                pull_over_q_gradient=gradients[-1]["pull_over_q_gradient"],
                **{key+"_min": min(row[key] for row in gradients) for key in gradient_names})


def main():
    report = dict(ticket=TICKET, tests={}, passed_all=False, status="running")
    write(PREFLIGHT, report)

    def record(name, result):
        report["tests"][name] = dict(passed=True, **result)
        write(PREFLIGHT, report)
        print(f"T5 preflight {name} PASS", flush=True)

    try:
        report["calibration"] = calibration()
        cfg = audit_config()
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        record("smoothness", smoothing())
        record("pending_resume", pending(cfg))
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
        cuda_setup(43)
        report["gpu"] = torch.cuda.get_device_name()
        assert "RTX 4080 SUPER" in report["gpu"], report["gpu"]
        batch, seen = fixture(cfg)
        record("static_bitwise_equivalence", equivalent(cfg, batch))
        record("complete_td3_update", updates(cfg, batch, seen))
        report.update(status="passed", passed_all=True, updated_at=now())
    except Exception as exc:
        report.update(status="paused", error=str(exc), traceback=traceback.format_exc(), updated_at=now())
        raise
    finally:
        write(PREFLIGHT, report)


if __name__ == "__main__":
    main()
