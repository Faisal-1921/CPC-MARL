from itertools import product
import numpy as np
from cvxopt import matrix, solvers


def three_bus():
    costs=np.array([15.,18.])
    slopes = np.array([.01,.008])
    minimum=np.zeros(2)
    capacity=np.array([500.,500.])
    demand=np.array([40.,40.])
    elasticity = np.array([.08,.06])
    maximum=np.array([500.,666.666666666667])
    flow=np.array([
        [-.333333333333333,0.,.333333333333333,-.333333333333334],
        [-.333333333333333,0.,.333333333333333, .666666666666667],
        [-.666666666666667,0.,.666666666666667, .333333333333333]
    ])
    limits=np.array([25.,1000.,1000.])
    return costs,slopes,minimum,capacity,demand,elasticity,maximum,flow,limits


def thirty_bus():
    costs=np.array([18.,20.,25.,22.,22.,16.])
    slopes = np.array([.25,.20,.20,.20,.20,.25])
    minimum=np.full(6,5.)
    capacity=np.array([100.,80.,50.,80.,50.,120.])
    demand=np.array([120.,130.,120.,135.,150.,95.,150.,125.,100.,150.,
                     90.,95.,90.,90.,160.,120.,150.,100.,95.,125.])
    elasticity = np.array([5.,5.5,4.5,5.,5.,3.,5.5,4.,4.5,5.,
                           3.5,3.5,3.5,3.5,6.,5.,6.,4.5,3.5,4.5])
    maximum=np.array([24.,23.63636364,26.66666667,27.,30.,
                      31.66666667,27.27272727,31.25,22.22222222,30.,
                      25.71428571,27.14285714,25.71428571,25.71428571,26.66666667,
                      24.,25.,22.22222222,27.14285714,27.77777778])
    flow=np.array([
        [.1287,.1288,.1132,.1036,.0982,0.,-.1288,-.1281,-.1280,-.1297,
         .7355,-.1095,-.1132,-.1105,-.1083,-.1117,-.1102,-.1087,-.1090,
         -.1091,-.1049,-.0982,-.0845,-.0329,0.,0.],
        [.0279,.0273,.0763,-.0078,-.0751,0.,-.0273,-.0297,-.0301,-.0247,
         -.0236,.0012,-.0763,.4634,.1093,-.0433,-.0120,.0716,.0493,
         .0373,.0064,.0751,.0290,.0113,0.,0.],
        [-.0323,-.0301,-.2171,.0907,-.0721,0.,.0301,.0393,.0408,.0202,
         .0174,-.1124,.2171,.1742,.1413,.5024,.7735,.0527,.0004,
         -.0278,-.0955,.0721,-.0213,-.0083,0.,0.]
    ])
    limits=np.array([10.,8.,10.])
    return costs,slopes,minimum,capacity,demand,elasticity,maximum,flow,limits


class Market:
    def __init__(self,n):
        if n==2:
            data=three_bus()
        elif n==6:
            data=thirty_bus()
        else:
            raise ValueError('Choose 2 or 6 generators')
        self.c,self.b,pmin,pmax,self.v,delta,qmax,flow,limits=data
        self.n=n
        loads=len(self.v)
        self.d = n+loads
        self.limit=3*self.c
        self.scale=self.limit/2
        self.lines=len(limits)
        self.low=np.r_[pmin,np.zeros(loads)]
        self.high=np.r_[pmax,qmax]
        identity=np.eye(self.d)
        self.H=np.diag(np.r_[self.b,delta])
        self.A=np.r_[-np.ones(n),np.ones(loads)]
        self.G=np.vstack([flow,-flow,-identity,identity])
        self.h=np.r_[limits,limits,-self.low,self.high]
        signs=list(product([-1.,1.],repeat=n-1))
        self.errors=np.zeros((len(signs),n))
        self.errors[:,1:]=np.array(signs)*.05*self.limit[1:]

    def solve(self,bids,precise=True):
        bids=np.asarray(bids,dtype=float)
        if bids.shape!=(self.n,) or not np.isfinite(bids).all():
            raise ValueError('Expected one finite bid per generator')
        if min(bids)<-1e-8 or max(bids-self.limit)>1e-8:
            raise ValueError('Bid outside the market limits')
        options={'show_progress':False}
        if precise:
            options.update(maxiters=150,refinement=2,abstol=1e-9,reltol=1e-10,feastol=1e-9)
        linear=matrix(np.r_[bids,-self.v])
        balance=matrix(self.A).T
        result=solvers.qp(matrix(self.H),linear,matrix(self.G),matrix(self.h),
                          balance,matrix(0.),options=options)
        if result['status']!='optimal':
            primal_error=result['primal infeasibility']
            dual_error=result['dual infeasibility']
            gap=result['gap']
            if primal_error>=1e-8 or dual_error>=1e-8 or gap>=1e-6:
                raise ArithmeticError('ISO clearing failed')
        dispatch=np.array(result['x']).ravel()
        multipliers=np.array(result['z']).ravel()
        k=self.lines
        line_price=multipliers[:k]-multipliers[k:2*k]
        congestion=self.G[:k,:self.n].T @ line_price
        price=result['y'][0]-congestion
        return dispatch,price

    def clear(self,bids):
        dispatch,price=self.solve(bids,precise=False)
        output=dispatch[:self.n]
        cost=.5*self.b*output**2+self.c*output
        revenue=output*price
        profit = revenue-cost
        return price,profit

    def scenarios(self,plan):
        bids=plan+self.errors
        return np.clip(bids,0,self.limit)


def shock(rng,shape):
    draws=rng.integers(0,2,size=shape)
    signs=2*draws-1
    error=.1*signs
    error[...,0]=0.
    return error
