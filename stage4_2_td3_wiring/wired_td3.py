"""Action-aware TD3 updates and reusable GPU solver graphs."""

from time import perf_counter

import numpy as np
import torch
from torch import nn

from agent import MSGPAgent
from experiments.direct_velocity_full_v1.rl.td3_adapter import project
from fused_runtime import FusedUKQP
from perception import unpack
from wiring_environment import CONTEXT, K, SCALE, check


class SolverGraph:
    def __init__(self, layer, grad):
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        self.grad = grad
        with torch.cuda.stream(self.stream):
            self.target = torch.zeros((256, 3), device="cuda", requires_grad=grad)
            self.context = torch.zeros((256, CONTEXT), device="cuda")
            self.context[:, -4] = self.context[:, -2] = 1.
            self.cotangent = torch.ones_like(self.target)
            with torch.set_grad_enabled(grad):
                for _ in range(4):
                    result = executed_action(layer, self.target, self.context)
                    if grad:
                        torch.autograd.grad(result, self.target, self.cotangent)
        self.stream.synchronize()
        self.forward_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.forward_graph, stream=self.stream), torch.set_grad_enabled(grad):
            self.result = executed_action(layer, self.target, self.context)
        if grad:
            self.backward_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.backward_graph, stream=self.stream, pool=self.forward_graph.pool()):
                self.derivative, = torch.autograd.grad(self.result, self.target, self.cotangent, retain_graph=True)
        self.calls = 0

    @torch.no_grad()
    def run(self, raw, context):
        self.target.copy_(raw)
        self.context.copy_(context)
        self.forward_graph.replay()
        self.calls += 1
        return self.result.clone()

    @torch.no_grad()
    def vjp(self, gradient):
        self.cotangent.copy_(gradient)
        self.backward_graph.replay()
        return self.derivative.clone()


class CapturedAction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw, context, graph):
        ctx.graph = graph
        return graph.run(raw, context)

    @staticmethod
    def backward(ctx, gradient):
        return ctx.graph.vjp(gradient), None, None


def decode_context(context):
    return (context[:, :3], context[:, 3:6],
            context[:, 6:6+K*3].reshape(-1, K, 3), context[:, 6+K*3:6+K*4],
            context[:, 6+K*4:6+K*5].bool())


def to_world(raw, context):
    c, s, allowed, _ = context[:, -4:].unbind(1)
    x, y, z = project(raw).unbind(1)
    return torch.stack((.8*(c*x-s*y), .8*(s*x+c*y), .3*z), dim=1) * allowed[:, None]


def executed_action(layer, raw, context):
    world = layer(to_world(raw, context), *decode_context(context)).v_H
    c, s = context[:, -4], context[:, -3]
    x, y, z = world.unbind(1)
    return torch.stack(((c*x+s*y)/.8, (-s*x+c*y)/.8, z/.3), dim=1)


class DifferentiableExecution:
    def __init__(self, mode):
        self.layer = FusedUKQP().cuda()
        self.mode = mode
        self.graphs = {}
        self.calls = {"inference": 0, "training": 0}

    def __call__(self, raw, context):
        grad = torch.is_grad_enabled() and raw.requires_grad
        self.calls["training" if grad else "inference"] += 1
        if self.mode != "graph" or len(raw) != 256:
            return executed_action(self.layer, raw, context)
        if grad not in self.graphs:
            self.graphs[grad] = SolverGraph(self.layer, grad)
        graph = self.graphs[grad]
        return CapturedAction.apply(raw, context, graph) if grad else graph.run(raw, context)


def norm(tensors):
    return torch.stack(torch._foreach_norm(list(tensors))).norm()


def parameter_norm(module):
    values = [p.grad for p in module.parameters() if p.grad is not None]
    return norm(values)


class WiredTD3(MSGPAgent):
    def __init__(self, cfg, group, executor=None, device="cuda"):
        super().__init__(cfg, True, device)
        self.group = group
        self.executor = executor
        self.diff = group == "Smoke-Diff"
        check(self.diff == (executor is not None), "Blackbox cannot own a differentiable execution path")
        check(self.actor.encoder.output_dim == 82 and self.dim == 784, "T3 shape mismatch")

    @torch.no_grad()
    def raw_action(self, observation):
        x = torch.as_tensor(observation, device=self.device).reshape(1, self.dim)
        return self.actor(unpack(x, True))[0].cpu().numpy()

    def update_batch(self, batch, *, synchronized_timing=False, loss_probe=False):
        c = self.config
        s, nxt = unpack(batch.state, True), unpack(batch.next_state, True)
        self.updates += 1
        if synchronized_timing:
            torch.cuda.synchronize()
        started = perf_counter()
        with torch.no_grad():
            noise = (torch.randn_like(batch.raw) * c["policy_noise"]).clamp(-c["noise_clip"], c["noise_clip"])
            next_raw = (self.actor_target(nxt) + noise).clamp(-1, 1)
            next_action = self.executor(next_raw, batch.next_context) if self.diff else next_raw
            q1_target, q2_target = self.critic_target(nxt, next_action)
            target = batch.reward + batch.mask * c["gamma"] * torch.minimum(q1_target, q2_target)
        critic_action = batch.executed if self.diff else batch.raw
        q1, q2 = self.critic(s, critic_action)
        critic_loss = nn.functional.mse_loss(q1, target) + nn.functional.mse_loss(q2, target)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        cg = nn.utils.clip_grad_norm_(self.critic.parameters(), c["grad_clip_norm"], error_if_nonfinite=True)
        self.critic_optimizer.step()
        if synchronized_timing:
            torch.cuda.synchronize()
        critic_ms = (perf_counter() - started) * 1000
        command_diff = (batch.raw - batch.executed).norm(dim=1)
        values = dict(critic_loss=critic_loss.detach(), critic_gradient=cg, q1_mean=q1.detach().mean(),
                      q2_mean=q2.detach().mean(), q1_p95=torch.quantile(q1.detach(), .95),
                      q2_p95=torch.quantile(q2.detach(), .95),
                      q_abs_max=torch.maximum(q1.detach().abs().amax(), q2.detach().abs().amax()),
                      active_fraction=batch.context[:, -1].mean(), command_diff_mean=command_diff.mean(),
                      command_diff_p95=torch.quantile(command_diff, .95))
        actor_ms = None
        if self.updates % c["policy_delay"] == 0:
            if synchronized_timing:
                torch.cuda.synchronize()
            begin_actor = perf_counter()
            self.critic.requires_grad_(False)
            try:
                raw = self.actor(s)
                action = self.executor(raw, batch.context) if self.diff else raw
                q_loss = -self.critic.Q1(s, action).mean()
                pull = .03 * (raw - action).square().mean() if self.diff else q_loss.new_zeros(())
                if loss_probe and self.diff:
                    params = tuple(self.actor.parameters())
                    qg = norm(torch.autograd.grad(q_loss, params, retain_graph=True))
                    pg = norm(torch.autograd.grad(pull, params, retain_graph=True))
                    values.update(negative_q_param_gradient=qg, pull_param_gradient=pg,
                                  pull_over_q_gradient=pg / qg.clamp_min(1e-20))
                self.actor_optimizer.zero_grad(set_to_none=True)
                loss = q_loss + pull
                loss.backward()
                encoder = self.actor.encoder
                values.update(actor_loss=loss.detach(), actor_negative_q=q_loss.detach(), actor_pull=pull.detach(),
                              actor_saturation=(raw.detach().abs() >= .99).float().mean(),
                              near_gradient=parameter_norm(encoder.near_net),
                              far_gradient=norm(p.grad for block in (encoder.far_conv, encoder.far_head)
                                                for p in block.parameters()),
                              head_gradient=parameter_norm(self.actor.policy))
                values["actor_gradient"] = nn.utils.clip_grad_norm_(self.actor.parameters(), c["grad_clip_norm"],
                                                                      error_if_nonfinite=True)
                self.actor_optimizer.step()
                self.actor_updates += 1
                with torch.no_grad():
                    for online, target_net in ((self.actor, self.actor_target), (self.critic, self.critic_target)):
                        torch._foreach_lerp_(list(target_net.parameters()), list(online.parameters()), c["tau"])
            finally:
                self.critic.requires_grad_(True)
            if synchronized_timing:
                torch.cuda.synchronize()
            actor_ms = (perf_counter() - begin_actor) * 1000
        measured = torch.stack([value.detach() for value in values.values()]).cpu().numpy()
        check(np.isfinite(measured).all(), "Nonfinite TD3 update")
        return dict(zip(values, map(float, measured), strict=True), critic_ms=critic_ms, actor_ms=actor_ms)
