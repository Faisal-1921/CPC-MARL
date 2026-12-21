import numpy as np
import torch
from torch import nn
from market import shock


def small_layer(inputs,outputs):
    layer=nn.Linear(inputs,outputs)
    nn.init.normal_(layer.weight,mean=0.,std=.1)
    return layer


class Actor(nn.Module):
    def __init__(self,n):
        super().__init__()
        if n==2:
            self.hidden=small_layer(1,64)
            self.output=small_layer(64,1)
        else:
            self.hidden=nn.Sequential(nn.Linear(1,128),nn.ReLU(),nn.Linear(128,64))
            self.output=nn.Linear(64,1)

    def forward(self,price):
        features=torch.relu(self.hidden(price))
        bid = self.output(features)
        return torch.tanh(bid)


class Critic(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.n=n
        if n==2:
            self.observation=small_layer(n,64)
            self.action=small_layer(n,64)
            self.hidden=small_layer(64,64)
            self.output=small_layer(64,1)
        else:
            self.observation=nn.Linear(n,128)
            self.action=nn.Linear(128+n,128)
            self.hidden=nn.Linear(128,64)
            self.output=nn.Linear(64,1)

    def forward(self,prices,bids):
        features=self.observation(prices)
        if self.n==2:
            joint=features+self.action(bids)
        else:
            combined=torch.cat([torch.relu(features),bids],dim=1)
            joint=self.action(combined)
        hidden=self.hidden(torch.relu(joint))
        return self.output(torch.relu(hidden))


class Bidders:
    def __init__(self,n,seed):
        self.n=n
        torch.manual_seed(seed)
        self.sample=np.random.default_rng(10000+seed)
        self.actors=[]
        self.actor_opt=[]
        for i in range(n):
            actor=Actor(n)
            self.actors.append(actor)
            optimizer=torch.optim.Adam(actor.parameters(),lr=.001)
            self.actor_opt.append(optimizer)

    def act(self,prices):
        actions=np.zeros(self.n)
        with torch.no_grad():
            for i in range(self.n):
                local_price=float(prices[i])
                observation=torch.tensor([[local_price]],dtype=torch.float32)
                actions[i]=self.actors[i](observation).item()
        return actions

    def batch(self,obs):
        actions=[]
        for i in range(self.n):
            price=obs[:,i:i+1].clone()
            bid=self.actors[i](price)
            actions.append(bid)
        return torch.cat(actions,dim=1)

    def update_actors(self,loss):
        for optimizer in self.actor_opt:
            optimizer.zero_grad(set_to_none=True)
        loss.backward()
        for i in range(self.n):
            params=self.actors[i].parameters()
            nn.utils.clip_grad_norm_(params,10.)
            self.actor_opt[i].step()

    def learn_cpc(self,cpc,prices,t):
        indices=self.sample.integers(t-100,t,100)
        obs=prices[indices]
        inputs=torch.tensor(obs,dtype=torch.float32)
        actions=self.batch(inputs)
        current=actions.detach().numpy()
        direction=cpc.direction(obs,current)
        gradient=-direction/len(obs)
        weights=torch.tensor(gradient,dtype=torch.float32)
        actor_loss=(actions*weights).sum()
        self.update_actors(actor_loss)


class MADDPG(Bidders):
    def __init__(self,n,seed):
        super().__init__(n,seed)
        self.perturb=np.random.default_rng(50000+seed)
        self.memory=np.zeros((1000,3*n),dtype=np.float32)
        self.count=0
        self.critics=[]
        self.critic_opt=[]
        for i in range(n):
            critic=Critic(n)
            self.critics.append(critic)
            optimizer=torch.optim.Adam(critic.parameters(),lr=.001)
            self.critic_opt.append(optimizer)

    def store(self,obs,bids,rewards):
        row=self.count%len(self.memory)
        self.memory[row]=np.r_[obs,bids,rewards]
        self.count+=1

    def learn(self):
        replay_size=min(self.count,len(self.memory))
        indices=self.sample.integers(0,replay_size,100)
        data=torch.from_numpy(self.memory[indices])
        obs,bids,rewards=data.split(self.n,dim=1)
        actions=self.batch(obs)
        sampled_error=shock(self.perturb,actions.shape)
        error=torch.tensor(sampled_error,dtype=actions.dtype)
        offers=torch.clamp(actions+error,-1,1)
        rivals=offers.detach()

        for i in range(self.n):
            critic=self.critics[i]
            optimizer=self.critic_opt[i]
            optimizer.zero_grad(set_to_none=True)
            predicted=critic(obs,bids)
            target=rewards[:,i:i+1]
            loss=nn.functional.mse_loss(predicted,target)
            loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(),10.)
            optimizer.step()

        losses=[]
        for i in range(self.n):
            critic=self.critics[i]
            critic.requires_grad_(False)
            own_offer=offers[:,i:i+1]
            joint=torch.cat([rivals[:,:i],own_offer,rivals[:,i+1:]],dim=1)
            expected_value=critic(obs,joint).mean()
            losses.append(-expected_value)
        self.update_actors(sum(losses))
        for critic in self.critics:
            critic.requires_grad_(True)
