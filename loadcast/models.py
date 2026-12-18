"""Two models with the same inputs: LightGBM per operator, and one small neural network shared by all of them."""
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from torch import nn

from .common import ZONES
from .features import FEATURES

BAS = list(ZONES)
PARAMS = {"objective": "l1", "learning_rate": 0.04, "num_leaves": 31, "min_data_in_leaf": 60, "feature_fraction": 0.7, "bagging_fraction": 0.8,
          "bagging_freq": 1, "lambda_l2": 5.0, "verbose": -1, "num_threads": 4, "seed": 7}


class Trees:
    """One LightGBM model per operator. With `alpha`, it predicts that quantile instead of the median."""
    name = "lightgbm"

    def __init__(self, rounds=700, alpha=None, features=None):
        self.rounds, self.alpha, self.features, self.models = rounds, alpha, features or FEATURES, {}

    def fit(self, x: pd.DataFrame):
        params = PARAMS | ({"objective": "quantile", "alpha": self.alpha} if self.alpha else {})
        for ba, g in x.dropna(subset=["target"]).groupby("ba"):
            self.models[ba] = lgb.train(params, lgb.Dataset(g[self.features], g["target"], categorical_feature=["dow"]), self.rounds)
        return self

    def ratio(self, x):
        out = pd.Series(np.nan, index=range(len(x)))
        for ba in x["ba"].unique():
            at = np.flatnonzero(x["ba"] == ba)
            out.iloc[at] = self.models[ba].predict(x.iloc[at][self.features])
        return out.to_numpy()

    def explain(self, x, top=5):
        """Per hour, the inputs that moved the forecast most: LightGBM's exact SHAP values (pred_contrib), as a share of the level."""
        out = []
        for i in range(len(x)):
            row = x.iloc[[i]]
            c = self.models[row["ba"].iloc[0]].predict(row[self.features], pred_contrib=True)[0][:-1]
            order = np.argsort(-np.abs(c))[:top]
            out.append([(self.features[j], float(c[j])) for j in order])
        return out


class Ranges:
    """A likely range for each hour, meant to hold the actual demand 8 times in 10.

    Quantile models alone are too narrow on new data, so the range is calibrated (conformalized quantile regression):
    the two quantile models learn on all but the last `hold` days, then each operator's range is widened by how far
    outside it those held-back days fell."""
    name = "range"

    def __init__(self, low=0.1, high=0.9, rounds=400, hold=60):
        self.parts, self.target, self.hold = [Trees(rounds, low), Trees(rounds, high)], high - low, hold

    def fit(self, x):
        x = x.dropna(subset=["target"])
        cut = x["day"].max() - pd.Timedelta(days=self.hold)
        train, cal = x[x["day"] <= cut], x[x["day"] > cut]
        for p in self.parts:
            p.fit(train)
        lo, hi = self._raw(cal)
        err = np.maximum(lo - cal["target"].to_numpy(), cal["target"].to_numpy() - hi)
        self.widen = {ba: float(np.quantile(err[(cal["ba"] == ba).to_numpy()], min(1.0, self.target * (1 + 1 / max(1, (cal["ba"] == ba).sum())))))
                      for ba in cal["ba"].unique()}
        return self

    def _raw(self, x):
        lo, hi = (p.ratio(x) for p in self.parts)
        return np.minimum(lo, hi), np.maximum(lo, hi)

    def ratio(self, x):
        lo, hi = self._raw(x)
        w = x["ba"].map(self.widen).fillna(0).to_numpy()
        return lo - w, hi + w


class Net(nn.Module):
    def __init__(self, n, width=128):
        super().__init__()
        self.ba, self.hour, self.dow = nn.Embedding(len(BAS), 6), nn.Embedding(24, 8), nn.Embedding(7, 3)
        self.body = nn.Sequential(nn.Linear(n + 17, width), nn.SiLU(), nn.Dropout(0.1), nn.Linear(width, width), nn.SiLU(), nn.Dropout(0.1), nn.Linear(width, 1))

    def forward(self, ba, hour, dow, x):
        return self.body(torch.cat([self.ba(ba), self.hour(hour), self.dow(dow), x], 1)).squeeze(1)


class Neural:
    """Averages three networks trained from different starting points, which is steadier than one."""
    name = "neural"
    numeric = [f for f in FEATURES if f not in ("hour", "dow")]

    def __init__(self, epochs=14, seeds=3):
        self.epochs, self.seeds = epochs, seeds

    def _tensors(self, x):
        v = ((x[self.numeric] - self.mean) / self.std).fillna(0).clip(-6, 6).to_numpy(np.float32)
        cats = [torch.tensor(a.astype(np.int64)) for a in (x["ba"].map(BAS.index).to_numpy(), x["hour"].to_numpy(), x["dow"].to_numpy())]
        return [*cats, torch.tensor(v)]

    def fit(self, x: pd.DataFrame):
        x = x.dropna(subset=["target"])
        self.mean, self.std = x[self.numeric].mean(), x[self.numeric].std().replace(0, 1)
        data, y = self._tensors(x), torch.tensor(x["target"].to_numpy(np.float32))
        self.nets = []
        for seed in range(self.seeds):
            torch.manual_seed(seed)
            net = Net(len(self.numeric))
            opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
            steps = self.epochs * (len(y) // 512 + 1)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
            for _ in range(self.epochs):
                for at in torch.randperm(len(y)).split(512):
                    opt.zero_grad()
                    nn.functional.l1_loss(net(*(t[at] for t in data)), y[at]).backward()
                    opt.step()
                    sched.step()
            self.nets.append(net.eval())
        return self

    def ratio(self, x):
        with torch.no_grad():
            return np.mean([n(*self._tensors(x)).numpy() for n in self.nets], 0)


class Blend:
    """The plain average of both. They make different mistakes, so it's usually better than either."""
    name = "blend"

    def __init__(self, parts=None):
        self.parts = parts or [Trees(), Neural()]

    def fit(self, x):
        for p in self.parts:
            p.fit(x)
        return self

    def ratio(self, x):
        return np.mean([p.ratio(x) for p in self.parts], 0)
