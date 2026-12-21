# CPC-MARL

Generators bid in a three-bus market with two generators or an IEEE 30-bus market with six generators. Each actor observes its own previous nodal price.

- [CPC](cpc.py) computes a profit curve for every historical bid profile and every execution error in a local price group. It averages the curves at each common bid and uses the resulting conditional profit function to update the actors.
- [MADDPG](maddpg.py) trains one centralized neural critic per generator using joint observations, executed bids and current rewards. The discount factor is zero.

## Run

Use a local Python environment with an interactive Matplotlib backend.

```bash
python -m pip install -r requirements.txt
python run-2Agent.py
python run-6Agent.py
```

For ordinary MADDPG, select the method at the same entry points.

```bash
python run-2Agent.py --method MADDPG
python run-6Agent.py --method MADDPG
```

Each run uses seed 20, 1,000 warm-up auctions and 8,000 training updates by default. A shorter run can be started with `python run-2Agent.py --method CPC --updates 100 --seed 20`.

## Training curves

Close each plot to open the next. The plots show intended bids before exploration, realized generator profits and the sum of those profits at each update. Faint lines show the raw values. Solid lines show exponential moving averages with decay 0.98.

CPC refreshes every 50 updates using the latest 100 observations. G1 submits its bid without execution error. Each other generator has an independent execution error of ±5% of its bid range, with clipping at the bid limits. All error combinations are included. The proximal update uses the upper hull of the breakpoints, interior maxima and a 257-point grid.

## Sources

The [market](market.py) parameters and network architectures follow [Liang et al.](https://doi.org/10.1109/TPWRS.2020.2999536) and their [reference implementation](https://github.com/yanchang-liang/agent-based-modeling-in-electricity-market-using-DDPG-algorithm/tree/e337500606416f92a5ac91fe1f3635b749d4ae21). The training design draws on [Lowe et al.](https://arxiv.org/abs/1706.02275) and the profit benchmark on [Harder et al.](https://doi.org/10.1145/3717413.3717419).
