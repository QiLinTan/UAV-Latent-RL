"""TD3 with separate zero-initialized first-layer input columns."""
import torch
from torch import nn

from experiments.rv1_range_cnn.td3 import RangeTD3
from features import GROUPS


class ResidualHead(nn.Module):
    def __init__(self,base,width):
        super().__init__()
        self.base = base
        self.added = nn.Linear(width,base[0].out_features,bias=False,
                               device=base[0].weight.device,dtype=base[0].weight.dtype)
        nn.init.zeros_(self.added.weight)

    def forward(self,base,extra):
        x = self.base[0](base)+self.added(extra)
        for index in range(1,len(self.base)):
            x = self.base[index](x)
        return x


class ExtraActor(nn.Module):
    def __init__(self,base,indices):
        super().__init__()
        self.encoder = base.encoder
        self.policy = ResidualHead(base.policy,len(indices))
        self.indices = indices

    def forward(self,obs):
        base = torch.cat((obs['state'],self.encoder(obs['image'])),dim=1)
        return self.policy(base,obs['extra'][:,self.indices])


class ExtraCritic(nn.Module):
    def __init__(self,base,indices):
        super().__init__()
        self.encoder = base.encoder
        self.q1 = ResidualHead(base.q1,len(indices))
        self.q2 = ResidualHead(base.q2,len(indices))
        self.indices = indices

    def inputs(self,obs,action):
        base = torch.cat((obs['state'],self.encoder(obs['image']),action),dim=1)
        return base,obs['extra'][:,self.indices]

    def forward(self,obs,action):
        x = self.inputs(obs,action)
        return self.q1(*x),self.q2(*x)

    def Q1(self,obs,action):
        return self.q1(*self.inputs(obs,action))


class FeatureTD3(RangeTD3):
    def __init__(self,config,contract,parent,group,device):
        super().__init__(config,contract,device=device)
        self.restore(parent)
        self.group = group
        self.sensor_frozen = False
        indices = GROUPS[group]
        if indices:
            self.actor = ExtraActor(self.actor,indices)
            self.actor_target = ExtraActor(self.actor_target,indices)
            self.critic = ExtraCritic(self.critic,indices)
            self.critic_target = ExtraCritic(self.critic_target,indices)
            self.actor_optimizer.add_param_group({'params':[self.actor.policy.added.weight]})
            self.critic_optimizer.add_param_group({'params':[self.critic.q1.added.weight,self.critic.q2.added.weight]})

    def tensor_observation(self,obs):
        tensor = super().tensor_observation(obs)
        if self.group!='E0':
            tensor['extra'] = torch.as_tensor(obs['extra'],device=self.device,dtype=torch.float32).reshape(1,-1)
        return tensor

    def update(self,replay):
        # The inherited TD3 update re-enables all Critic gradients after updating the Actor.
        self.critic.encoder.requires_grad_(not self.sensor_frozen)
        return super().update(replay)

    def freeze_sensor(self,freeze):
        self.sensor_frozen = freeze
        self.actor.encoder.requires_grad_(not freeze)
        self.critic.encoder.requires_grad_(not freeze)

    def feature_norms(self):
        if self.group=='E0':
            return {}
        return {k:float(m.added.weight.detach().norm()) for k,m in
                (('actor',self.actor.policy),('q1',self.critic.q1),('q2',self.critic.q2))}


def verify_migration(base,groups,batch):
    """Compare raw Actor and both critics, online and target, on real Replay."""
    obs,action,_,_,_ = batch
    result = {}
    with torch.no_grad():
        for name,candidate in groups.items():
            comparisons = [(base.actor(obs),candidate.actor(obs)),
                           (base.actor_target(obs),candidate.actor_target(obs))]
            for k in ('critic','critic_target'):
                comparisons.extend(zip(getattr(base,k)(obs,action),getattr(candidate,k)(obs,action),strict=True))
            error = max(float((a-b).abs().max()) for a,b in comparisons)
            if error!=0. or any(candidate.feature_norms().values()):
                raise RuntimeError(f'{name} initial function changed by {error}')
            for k in ('actor_optimizer','critic_optimizer'):
                left = getattr(base,k).state_dict()
                right = getattr(candidate,k).state_dict()
                if left['param_groups'][0]!=right['param_groups'][0] or left['state'].keys()!=right['state'].keys():
                    raise RuntimeError(f'{name} Adam inherited state changed')
                for i, values in left['state'].items():
                    for key,value in values.items():
                        torch.testing.assert_close(value,right['state'][i][key],atol=0.,rtol=0.)
            result[name] = dict(max_actor_critic_target_error=error,optimizer_moments_exact=True)
    return result

