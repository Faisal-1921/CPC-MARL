import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from cpc import CPC
from market import Market, shock
from maddpg import Bidders, MADDPG


def train(n,method,seed,updates):
    if updates<1:
        raise ValueError('Use at least one update')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    market=Market(n)
    if method=='CPC':
        agent=Bidders(n,seed)
        cpc=CPC(market)
    elif method=='MADDPG':
        agent=MADDPG(n,seed)
    else:
        raise ValueError('Choose CPC or MADDPG')

    rng=np.random.RandomState(seed)
    errors=np.random.default_rng(seed+30000)
    state=rng.rand(n)
    noise=1.
    warmup=1000
    rounds=warmup+updates
    prices=np.zeros((rounds,n))
    plans=np.zeros_like(prices)
    rewards=np.zeros((updates,n))
    for t in range(rounds):
        step=t-warmup
        refresh=step>=0 and step%50==0
        if method=='CPC' and refresh:
            cpc.refresh(prices[:t],plans[:t])
        prices[t]=state
        action=agent.act(state)
        plans[t]=(1+action)*market.scale
        exploration=noise*rng.randn(n)
        noisy=np.clip(action+exploration,-1,1)
        error=shock(errors,n)
        actual=np.clip(noisy+error,-1,1)
        submitted=(1+actual)*market.scale
        price,reward=market.clear(submitted)
        if method=='MADDPG':
            agent.store(state,actual,reward/1000.)
        state=price/30.
        if step<0:
            continue
        rewards[step]=reward
        if method=='CPC':
            agent.learn_cpc(cpc,prices,t)
        else:
            agent.learn()
        if n==2 and noise>.03:
            noise*=.999
        if n==6 and noise>.05:
            noise*=.9993
        completed=step+1
        if completed%100==0:
            print(method,completed,'/',updates,flush=True)
    return plans[warmup:],rewards


def ema(values):
    smooth=np.zeros_like(values,dtype=float)
    smooth[0]=values[0]
    for i in range(1,len(values)):
        previous=.98*smooth[i-1]
        smooth[i]=previous+.02*values[i]
    return smooth


def plot_curve(steps,values,label):
    if len(steps)==1:
        plt.plot(steps,values,'o',label=label)
        return
    line=plt.plot(steps,values,alpha=.2,linewidth=.6)
    color=line[0].get_color()
    smoothed=ema(values)
    plt.plot(steps,smoothed,color=color,label=label)


def plot_training(bids,rewards):
    updates,n=bids.shape
    steps=np.arange(1,updates+1)

    plt.figure()
    for i in range(n):
        name='G'+str(i+1)
        plot_curve(steps,bids[:,i],name)
    plt.xlabel('Training updates')
    plt.ylabel('Bid ($/MWh)')
    plt.legend()
    plt.show(block=True)

    plt.figure()
    for i in range(n):
        name='G'+str(i+1)
        plot_curve(steps,rewards[:,i],name)
    plt.xlabel('Training updates')
    plt.ylabel('Reward ($)')
    plt.legend()
    plt.show(block=True)

    total=rewards.sum(axis=1)
    plt.figure()
    plot_curve(steps,total,'Total reward')
    plt.xlabel('Training updates')
    plt.ylabel('Total reward ($)')
    plt.show(block=True)


def run(n):
    parser=argparse.ArgumentParser(description=str(n)+' generators')
    parser.add_argument('--method',choices=['CPC','MADDPG'],default='CPC')
    parser.add_argument('--seed',type=int,default=20)
    parser.add_argument('--updates',type=int,default=8000)
    args=parser.parse_args()
    if args.updates<1:
        parser.error('Use at least one training update')
    bids,rewards=train(n,args.method,args.seed,args.updates)
    plot_training(bids,rewards)
