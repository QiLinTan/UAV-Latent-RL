"""Frozen balanced Replay sampling with explicit current and next CPU QP snapshots."""

from typing import NamedTuple

import numpy as np
import torch

from wiring_environment import CONTEXT, check, empty_context


class Row(NamedTuple):
    state: np.ndarray
    raw: np.ndarray
    executed: np.ndarray
    next_state: np.ndarray
    reward: float
    done: bool
    stage: int
    context: np.ndarray


class Batch(NamedTuple):
    state: torch.Tensor
    raw: torch.Tensor
    executed: torch.Tensor
    next_state: torch.Tensor
    reward: torch.Tensor
    mask: torch.Tensor
    context: torch.Tensor
    next_context: torch.Tensor


class Ring:
    def __init__(self, capacity, seed):
        self.capacity = capacity
        self.size = self.pointer = self.total = 0
        self.rng = np.random.default_rng(seed)
        self.states = np.empty((capacity, 784), np.float32)
        self.next_states = np.empty_like(self.states)
        self.raw = np.empty((capacity, 3), np.float32)
        self.executed = np.empty_like(self.raw)
        self.rewards = np.empty((capacity, 1), np.float32)
        self.done = np.empty((capacity, 1), bool)
        self.stage = np.empty(capacity, np.uint8)
        self.contexts = np.empty((capacity, CONTEXT), np.float32)
        self.next_contexts = np.empty_like(self.contexts)

    def columns(self):
        return (self.states, self.raw, self.executed, self.next_states, self.rewards,
                self.done, self.contexts, self.next_contexts)

    def add(self, row, next_context):
        p = self.pointer
        for col, value in zip(self.columns(), (*row[:6], row.context, next_context), strict=True):
            col[p] = value
        self.stage[p] = row.stage
        self.pointer = (p + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        self.total += 1

    def sample(self, count):
        indices = self.rng.integers(self.size, size=count)
        values = [value[indices] for value in self.columns()]
        values[5] = (~values[5]).astype(np.float32)
        return values, np.bincount(self.stage[indices], minlength=4)

    def export(self):
        return dict(size=self.size, pointer=self.pointer, total=self.total, rng=self.rng.bit_generator.state,
                    columns=[value[:self.size].copy() for value in (*self.columns(), self.stage)])

    def import_state(self, state):
        self.size, self.pointer, self.total = (state[k] for k in ("size", "pointer", "total"))
        self.rng.bit_generator.state = state["rng"]
        for array, saved in zip((*self.columns(), self.stage), state["columns"], strict=True):
            array[:self.size] = saved


class ContextReplay:
    def __init__(self, td, seed):
        self.main = Ring(td["buffer_size"], seed)
        self.success = [Ring(td["success_replay_size"] // 4, seed + 10*(stage+1)) for stage in range(4)]
        self.fraction = td["success_replay_fraction"]
        self.exposure = np.zeros(4, np.int64)
        self.sampled_main = np.zeros(4, np.int64)
        self.sampled_success = np.zeros(4, np.int64)
        self.pending = None
        self.episode = []

    def accept(self, row, success):
        if self.pending is not None:
            check(np.array_equal(self.pending.next_state, row.state) and self.pending.stage == row.stage,
                  "Pending transition is not from the current decision")
            self.commit(self.pending, row.context)
        self.pending = None
        if row.done:
            self.commit(row, empty_context())
            if success:
                for value, next_context in self.episode:
                    self.success[row.stage].add(value, next_context)
            self.episode.clear()
        else:
            self.pending = row

    def commit(self, row, next_context):
        self.main.add(row, next_context)
        self.exposure[row.stage] += 1
        self.episode.append((row, next_context.copy()))

    def sample(self, n, device="cuda"):
        active = [ring for ring in self.success if ring.size]
        taken = int(n * self.fraction) if active else 0
        main, histogram = self.main.sample(n - taken)
        batches = [main]
        self.sampled_main += histogram
        for i, ring in enumerate(active):
            count = taken // len(active) + int(i < taken % len(active))
            if count:
                values, histogram = ring.sample(count)
                self.sampled_success += histogram
                batches.append(values)
        order = torch.randperm(n).numpy()
        return Batch(*(torch.from_numpy(np.concatenate(values, axis=0)[order]).to(device)
                       for values in zip(*batches)))

    def export(self):
        return dict(main=self.main.export(), success=[ring.export() for ring in self.success],
                    exposure=self.exposure.copy(), sampled_main=self.sampled_main.copy(),
                    sampled_success=self.sampled_success.copy(), pending=self.pending, episode=self.episode[:])

    def import_state(self, data):
        self.main.import_state(data["main"])
        for ring, state in zip(self.success, data["success"], strict=True):
            ring.import_state(state)
        for key in ("exposure", "sampled_main", "sampled_success", "pending", "episode"):
            setattr(self, key, data[key])
