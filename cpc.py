from itertools import combinations
import numpy as np


def value(coef,x):
    constant=coef[...,0]
    linear=coef[...,1]
    quadratic=coef[...,2]
    slope=linear+x*quadratic
    return constant + x*slope


class Clearing:
    def __init__(self,market):
        self.m=market
        self.cells={}

    def basis(self,rows):
        # Eqs. (9)-(10) Dispatch and nodal price on one active set
        m=self.m
        key=tuple(rows)
        if key in self.cells:
            return self.cells[key]
        rows=list(rows)
        active_rows=m.G[rows]
        D=np.vstack([m.A,active_rows])
        k=len(D)
        if np.linalg.matrix_rank(D,tol=1e-10)<k:
            return None
        zeros=np.zeros((k,k))
        K=np.block([[m.H,D.T],[D,zeros]])
        rhs=np.zeros((m.d+k,m.n+1))
        rhs[:,0]=np.r_[np.zeros(m.n),m.v,0,m.h[rows]]
        rhs[:m.n,1:] = -np.eye(m.n)
        z=np.linalg.solve(K,rhs)
        X=z[:m.d]
        mu=np.zeros((len(m.h),m.n+1))
        mu[rows]=z[m.d+1:]
        balance_price=z[m.d]
        line_count=2*m.lines
        line_sensitivity=m.G[:line_count,:m.n]
        congestion=line_sensitivity.T @ mu[:line_count]
        price=balance_price-congestion
        margin=-m.G @ X
        margin[:,0] += m.h
        margin[rows]=mu[rows]
        self.cells[key]=(X,price,margin)
        return self.cells[key]

    def locate(self,bids):
        m=self.m
        b=np.r_[1.,bids]
        for cell in reversed(self.cells.values()):
            margins=cell[2] @ b
            if min(margins)>=-1e-10:
                return cell
        x,_=m.solve(bids)
        bids_above_demand=min(bids)>=max(m.v)
        no_trade=max(abs(x))<1e-7
        if m.n==2 and bids_above_demand and no_trade:
            return self.basis([6,7,9])
        slack=m.h-m.G @ x
        possible=np.flatnonzero(slack<.03)
        max_drop=min(4,len(possible))
        for drop in range(max_drop+1):
            active_count=len(possible)-drop
            for rows in combinations(possible,active_count):
                cell=self.basis(rows)
                if cell is None:
                    continue
                X,_,M=cell
                min_margin=min(M @ b)
                dispatch_error=max(abs(X @ b-x))
                if min_margin>=-1e-8 and dispatch_error<.05:
                    return cell
        raise ArithmeticError('No feasible clearing basis')

    def pieces(self,bids,i):
        m=self.m
        U=m.limit[i]
        base=np.r_[1.,bids]
        base[i+1]=0.
        todo=[(0.,U)]
        parts=[]
        while todo:
            left,right=todo.pop()
            width=right-left
            mid = left+.48219*width
            test=base[1:].copy()
            test[i]=mid
            X,L,M=self.locate(test)
            margin=M @ base
            slope=M[:,i+1]
            rising=slope>1.e-11
            falling=slope< -1.e-11
            lower_bounds=-margin[rising]/slope[rising]
            upper_bounds=-margin[falling]/slope[falling]
            lo=np.max(lower_bounds,initial=left)
            hi=np.min(upper_bounds,initial=right)
            outside=mid<lo-1e-7 or mid>hi+1e-7
            if hi<=lo or outside:
                raise ArithmeticError('Invalid active interval')
            if lo-left>1e-9:
                todo.append((left,lo))
            else:
                lo=left
            if right-hi>1e-9:
                todo.append((hi,right))
            else:
                hi=right
            output=X[i] @ base
            output_slope=X[i,i+1]
            price=L[i] @ base
            price_slope=L[i,i+1]
            markup=price-m.c[i]
            cost_slope=m.b[i]

            base_cost=.5*cost_slope*output*output
            c0=output*markup-base_cost
            volume_effect=output_slope*markup
            price_effect=output*price_slope
            cost_effect=cost_slope*output*output_slope
            c1=volume_effect+price_effect-cost_effect
            curvature_cost=.5*cost_slope*output_slope*output_slope
            c2=output_slope*price_slope-curvature_cost
            coefficients=np.array([c0,c1,c2])
            parts.append((lo,hi,coefficients))
            if len(parts)>128:
                raise ArithmeticError('Too many active intervals')
        parts.sort()
        return parts


def shifted(parts,error,U):
    result=[]
    if error<0:
        first_coef=parts[0][2]
        profit_at_zero=first_coef[0]
        result.append((0.,-error,np.array([profit_at_zero,0.,0.])))
    for left,right,coef in parts:
        a=max(0.,left-error)
        b=min(U,right-error)
        if a<b:
            c0,c1,c2=coef
            shift=c0+c1*error
            constant=shift+c2*error**2
            linear=c1+2*error*c2
            new_coef=np.array([constant,linear,c2])
            result.append((a,b,new_coef))
    if error>0:
        last=value(parts[-1][2],U)
        result.append((U-error,U,np.array([last,0.,0.])))
    return result


class Profit:
    def __init__(self,U,terms):
        # Eqs. (15)-(17) Average scenario profits at the same bid
        self.U = U
        mass=0.
        start=np.zeros(3)
        breaks=[]
        changes=[]
        for weight,parts in terms:
            mass += weight
            start+=weight*parts[0][2]
            for j in range(1,len(parts)):
                left,_,coef=parts[j]
                previous_coef=parts[j-1][2]
                change=coef-previous_coef
                breaks.append(left)
                changes.append(weight*change)
        if abs(mass-1)>1e-8:
            raise ValueError('Scenario probabilities must sum to one')
        if breaks:
            order=np.argsort(breaks)
            sorted_breaks=np.array(breaks)[order]
            sorted_changes=np.array(changes)[order]
            cumulative_change=np.cumsum(sorted_changes,axis=0)
            coef=np.vstack([start,start+cumulative_change])
            edges=np.r_[0.,sorted_breaks,U]
            widths=np.diff(edges)
            keep=widths>1e-10
            left_edges=edges[:-1]
            self.left=left_edges[keep]
            self.coef=coef[keep]
        else:
            self.left=np.array([0.])
            self.coef=np.array([start])
        self.left[0]=0.
        right=np.r_[self.left[1:],U]
        if len(self.left)>1:
            x=self.left[1:]
            left_profit=value(self.coef[:-1],x)
            right_profit=value(self.coef[1:],x)
            jump=left_profit-right_profit
            if max(abs(jump))>3e-5:
                raise ArithmeticError('Discontinuous profit at a breakpoint')

        linear=self.coef[:,1]
        quadratic=self.coef[:,2]
        concave=quadratic< -1e-12
        peak=-linear[concave]/(2*quadratic[concave])
        left_edge=self.left[concave]
        right_edge=right[concave]
        inside=(peak>left_edge) & (peak<right_edge)
        stationary_bids=peak[inside]
        candidates=np.r_[self.left,U,stationary_bids]
        self.points=np.unique(candidates)
        profits=self.at(self.points)
        best_index=np.argmax(profits)
        self.best=self.points[best_index]
        self.bound=profits[best_index]

    def at(self,u):
        j=np.searchsorted(self.left,u,side='right')-1
        return value(self.coef[j],u)

    def hull(self):
        # Eq. (19) Upper hull for the proximal update
        grid=np.linspace(0.,self.U,257)
        candidates=np.r_[self.points,grid]
        x=np.unique(candidates)
        y=self.at(x)
        keep=[]
        for j in range(len(x)):
            while len(keep)>=2:
                a,b=keep[-2:]
                left_gain=y[b]-y[a]
                right_gain=y[j]-y[b]
                left_width=x[b]-x[a]
                right_width=x[j]-x[b]
                first=left_gain*right_width
                second=right_gain*left_width
                if first>second:
                    break
                keep.pop()
            keep.append(j)
        self.x=x[keep]
        self.loss=self.bound-y[keep]
        loss_change=np.diff(self.loss)
        bid_change=np.diff(self.x)
        self.slopes=loss_change/bid_change

    def prox(self,u,tau):
        thresholds=self.x[1:]+tau*self.slopes
        index=np.searchsorted(thresholds,u)
        segment_count=len(self.slopes)
        k=np.minimum(index,segment_count-1)
        left=self.x[k]
        right=self.x[k+1]
        trial_bid=u-tau*self.slopes[k]
        target=np.clip(trial_bid,left,right)
        beyond_last=index==segment_count
        return np.where(beyond_last,self.U,target)


class CPC:
    def __init__(self,m):
        self.m=m
        self.iso=Clearing(m)
        self.models=[]

    def conditional(self,i,plans):
        m=self.m
        U=m.limit[i]
        terms=[]
        if len(plans)==0:
            raise ValueError('At least one bid profile is required')
        scenario_count=len(plans)*len(m.errors)
        weight=1./scenario_count
        for plan in plans:
            offers=m.scenarios(plan)
            for j in range(len(offers)):
                bids=offers[j].copy()
                bids[i]=0.
                profit_pieces=self.iso.pieces(bids,i)
                own_error=m.errors[j,i]
                parts=shifted(profit_pieces,own_error,U)
                terms.append((weight,parts))
        return Profit(U,terms)

    def refresh(self,prices,proposals):
        self.models=[]
        window=100
        min_samples=15
        min_price_range=1e-6
        recent_prices=prices[-window:]
        recent_bids=proposals[-window:]
        for i in range(self.m.n):
            local_prices=recent_prices[:,i]
            cut=np.median(local_prices)
            low=local_prices<=cut
            high=local_prices>cut

            low_count=low.sum()
            high_count=high.sum()
            price_range=np.ptp(local_prices)
            smaller_group=min(low_count,high_count)
            too_few_samples=smaller_group<min_samples
            nearly_constant=price_range<min_price_range

            if too_few_samples or nearly_constant:
                cut=np.inf
                groups=[recent_bids]
            else:
                groups=[recent_bids[low],recent_bids[high]]

            curves=[]
            for group_bids in groups:
                curve=self.conditional(i,group_bids)
                curve.hull()
                curves.append(curve)
            self.models.append((cut,curves))

    def direction(self,obs,actions):
        # Eq. (21) Convert the bid step to an actor gradient
        grad=np.zeros_like(actions,dtype=float)
        for i in range(self.m.n):
            scale=self.m.scale[i]
            tau=scale**2/1000
            cut,curves=self.models[i]
            local_prices=obs[:,i]
            for j in range(len(curves)):
                if j==0:
                    selected=local_prices<=cut
                else:
                    selected=local_prices>cut
                action=actions[selected,i].astype(float)
                current_bid=scale*(1+action)
                target_bid=curves[j].prox(current_bid,tau)
                bid_change=target_bid-current_bid
                direction=bid_change/tau
                grad[selected,i]=scale*direction/1000
        return grad
