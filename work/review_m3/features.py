"""Decision-time RV1 observations and replay with aligned real feature sidecars."""
import copy
from time import perf_counter_ns

import numpy as np
import torch

from experiments.direct_velocity_full_v1.contracts import yaw_from_quaternion, yaw_rotation
from experiments.rv1_range_cnn.replay import Replay, SuccessReplay

FEATURE_SCHEMA = 'state18_accel3_axis8plus2_valid_v1'
WIDTH = 14
GROUPS = {'E0': (), 'E1': (0,1,2), 'E2': tuple(range(3,14)), 'E3': tuple(range(14))}
OK = ('unchanged', 'directional_limit')
ANGLES = np.arange(8) * np.pi/4
RAYS = np.vstack((np.c_[np.cos(ANGLES),np.sin(ANGLES),np.zeros(8)], [[0,0,1],[0,0,-1]]))
SPEEDS = np.r_[np.full(8,.8),.3,.3]


def axis_envelope(limiter, rotation, args):
    """Collinear limits for pure horizontal rays and pure upward/downward motion."""
    _, details = limiter.constrain(np.zeros(3), *args)
    if details['reason'] not in OK:
        return np.zeros(11, np.float32), details['reason']
    constraints = details['constraints']
    rays = RAYS @ rotation.T
    values = SPEEDS.copy()
    if constraints:
        normals = np.asarray([d['direction'] for d in constraints])
        caps = np.asarray([d['cap'] for d in constraints])
        products = normals @ rays.T
        ratios = np.full_like(products, np.inf)
        np.divide(caps[:,None], products, where=products>1e-12, out=ratios)
        values = np.minimum(values, ratios.min(axis=0))
    # Horizontal geometry for a pure horizontal ray uses exactly the zero-z slab.
    # Vertical rays can widen that slab but horizontal normals are orthogonal to them.
    # Recheck at the proposed endpoint to catch any vertical-dependent limiter fallback.
    for i in (8,9):
        if values[i] > 1e-9:
            endpoint = values[i]*rays[i]
            resolved, diagnostic = limiter.constrain(endpoint, *args)
            if diagnostic['reason'] not in OK:
                return np.zeros(11, np.float32), diagnostic['reason']
            if np.linalg.norm(resolved-endpoint)>1e-7:
                values[i] = max(0., min(values[i],float(resolved@rays[i])))
    return np.r_[np.clip(values/SPEEDS,0.,1.),1.].astype(np.float32), 'valid'


def observe(env, limiter, observation, include_feasible=True, terminal_ref=None, telemetry=None):
    start = perf_counter_ns()
    base = env.base_env
    ref = terminal_ref or env.controller.rg.snapshot()
    rotation = yaw_rotation(yaw_from_quaternion(base.quat[0]))
    acceleration = rotation.T @ np.asarray(ref.acceleration) / env.controller.rg.limits.acceleration
    args = (base.pos[0].copy(),base.vel[0].copy(),ref.velocity,ref.acceleration,env.lidar.cache,
            base.physics_ticks/240.,base.COLLISION_R,base.COLLISION_H/2)
    envelope, reason = axis_envelope(limiter,rotation,args) if include_feasible else (np.empty(0),None)
    extra = np.r_[acceleration,envelope].astype(np.float32)
    if not np.isfinite(extra).all():
        raise FloatingPointError('nonfinite observation')
    if telemetry is not None:
        telemetry.update(feature_us=(perf_counter_ns()-start)/1000, validity_reason=reason)
    return dict(observation, extra=extra)


def capture_final_reference(env):
    execution = env.controller
    native = execution.finish_episode
    env.final_ref = None
    def finish():
        env.final_ref = execution.rg.snapshot()
        return native()
    execution.finish_episode = finish


class FeatureRing(Replay):
    def __init__(self,capacity,contract,seed):
        super().__init__(capacity,contract,seed)
        self.states = np.zeros((capacity,18+WIDTH),np.float32)
        self.next_states = np.zeros_like(self.states)

    def encode_observation(self,obs):
        state, q, masks = super().encode_observation({k:v for k,v in obs.items() if k!='extra'})
        feature = np.asarray(obs['extra'],np.float32)
        if feature.shape!=(WIDTH,) or not np.isfinite(feature).all():
            raise ValueError('a real aligned feature vector is required on both sides of the transition')
        return np.r_[state,feature], q, masks

    def _batch(self,indices,next_state=False):
        obs = super()._batch(indices,next_state)
        state = obs['state']
        obs['state'],obs['extra'] = state[:,:18],state[:,18:]
        return obs


class SharedReplay(SuccessReplay):
    def __init__(self,contract,capacity,success_capacity,fraction,seed):
        self.contract = contract
        self.fraction = fraction
        self.main = FeatureRing(capacity,contract,seed)
        self.success = {d:FeatureRing(success_capacity//4,contract,seed+d) for d in (10,20,30,40)}
        self.pending = []
        self.last_sample_counts = {}

    def payload(self):
        return dict(schema=FEATURE_SCHEMA,contract=self.contract,fraction=self.fraction,main=self.main.payload(),
                    success={d:r.payload() for d,r in self.success.items()},pending=self.pending)

    @classmethod
    def from_payload(cls,payload,contract):
        if payload['schema']!=FEATURE_SCHEMA or payload['contract']!=contract:
            raise ValueError('feature/parent Replay contract mismatch')
        obj = cls(contract,payload['main']['capacity'],sum(x['capacity'] for x in payload['success'].values()),
                  payload['fraction'],0)
        for ring, data in [(obj.main,payload['main']),*((obj.success[d],v) for d,v in payload['success'].items())]:
            if not 0<=data['size']<=ring.capacity or not 0<=data['pointer']<ring.capacity:
                raise ValueError('invalid ring boundaries')
            for name, array in data['arrays'].items():
                view = getattr(ring,name)[:data['size']]
                if view.shape!=array.shape or view.dtype!=array.dtype:
                    raise ValueError('invalid Replay restoration shape or dtype')
                view[:] = array
            ring.size,ring.pointer,ring.total = data['size'],data['pointer'],data['total']
            ring.rng.bit_generator.state = data['rng']
        obj.pending = payload['pending']
        return obj


class MixedReplay:
    def __init__(self,left,right):
        self.left,self.right = left,right

    def sample(self,n):
        def merge(a,b):
            if isinstance(a,dict):
                return {k:merge(v,b[k]) for k,v in a.items()}
            return torch.cat((a,b),dim=0)
        return tuple(merge(a,b) for a,b in zip(self.left.sample(n//2),self.right.sample(n-n//2),strict=True))

