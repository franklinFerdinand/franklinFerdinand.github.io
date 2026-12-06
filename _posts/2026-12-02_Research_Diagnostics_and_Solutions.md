# Quantitative Research：11 类数据现象、诊断与解决代码

> Kaggle 数据项目复习手册。重点不是堆模型，而是观察现象 → 提出假设 → 编写对照实验 → 样本外验证 → 解释结果。
>
> 以下代码是可修改的研究模板，不代表任何比赛的实测结果。默认主指标 MAE（越小越好），如果题目要求 RMSE、RMSPE 或加权 R²，请统一替换评价函数及相应训练目标。不要直接用于禁止 AI 或外部材料的正式考核；按考核规则使用，提前练习即可。

## 快速索引

| 现象 | 先检查 | 优先实验 |
|---|---|---|
| 不同日期分数差异大 | 按日损失、样本量、状态 | 多段验证、近期窗口 |
| 不同股票表现差异大 | 股票误差、样本量 | Global vs Local、分组特征 |
| 极端样本贡献大部分损失 | 损失集中度、异常来源 | 鲁棒损失、异常标记 |
| 目标存在显著自相关 | ACF、标签可见时间 | Lag / Rolling、Persistence |
| 股票之间高度联动 | 同期相关矩阵 | 横截面特征、聚类、KNN |
| 特征分布随时间改变 | 分布、Adversarial AUC | 截面 Rank、尺度归一化 |
| 预测整体偏高/偏低 | 残差、分箱校准 | Offset / Scaling |
| Ridge 与 LGBM 表现接近 | 残差是否还有信号 | 非线性、交互、残差模型 |
| 训练好、验证差 | Generalization Gap | 正则化、泄漏排查 |
| 两模型相近但错误不同 | 残差相关性 | Blend / Stacking |
| 旧数据使分数下降 | 窗口长度与分布变化 | 时间衰减权重 |

## 0. 统一准备：数据、指标、验证与模型

假设每行是一只股票在一个时刻的观测：

- `date_id`：按时间递增的日期；`time_id`：日内时点；`stock_id`：标的 ID；`target`：目标。
- 下文假定已存在 pandas DataFrame `df`，并将实际的字段名替换成下面常量。若仅有时间戳，先提取日期及日内顺序。对于 ORV 被打乱的 time_id，不可直接假定数字大小等于时间先后。
- `FEATS` 手工指定预测时已知的数值特征；严禁把未来标签、回填字段、结果字段误放入特征。
- 为便于复用，以下模块各自从相同的初始数据出发；建议一次执行一节，而不是盲目将所有特征叠加。先运行本节，再按顺序运行所需章节内部的代码块。第 1–11 节的验证集是开发集，最终盲测需另行保留。

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

D, T, S, Y = "date_id", "time_id", "stock_id", "target"
FEATS = ["feature_00", "feature_01"]  # 必须换成已知、合法输入列

df = df.sort_values([D, T, S]).reset_index(drop=True).copy()
assert not df.duplicated([D, T, S]).any(), "先明确重复行的含义"
assert df[[D, T, S, Y]].notna().all().all()
df[FEATS] = df[FEATS].replace([np.inf, -np.inf], np.nan)

dates = sorted(df[D].unique())
assert len(dates) >= 15, "时间段太少，需单独设计验证"
cut = int(len(dates) * 0.8)

# GAP 以日期数计。若标签跨越训练/验证边界，需要按实际
# 标签结束时间 purge，而不只是任意设 gap=0。
GAP = 0
train_dates = dates[:cut-GAP]
valid_dates = dates[cut:]
train = df[df[D].isin(train_dates)].copy()
valid = df[df[D].isin(valid_dates)].copy()
FEATS = [c for c in FEATS if train[c].notna().any()]
assert FEATS, "训练期没有可用特征"

def score(y, p):
    return mean_absolute_error(y, p)  # 全部实验使用同一指标

def rmse(y, p):
    return np.sqrt(mean_squared_error(y, p))

def rmspe(y, p):
    y, p = np.asarray(y), np.asarray(p)
    # 仅适用于严格非零目标，零值需按题目规则处理
    assert np.all(y != 0)
    return np.sqrt(np.mean(((y-p)/y)**2))

def weighted_r2(y, p, w):
    y, p, w = map(np.asarray, (y, p, w))
    return 1 - np.sum(w*(y-p)**2)/np.sum(w*y**2)

ridge = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
    ("model", Ridge(alpha=10))
])

# 安装 LightGBM 后优先使用；否则用 sklearn 直方图梯度提升。
try:
    from lightgbm import LGBMRegressor
    tree = LGBMRegressor(n_estimators=300, learning_rate=0.05,
                         num_leaves=31, verbosity=-1, random_state=0)
except ImportError:
    tree = HistGradientBoostingRegressor(max_iter=300,
                                          learning_rate=0.05,
                                          max_leaf_nodes=31, early_stopping=False,
                                          random_state=0)

# 仅数值列；类别变量可额外使用 OneHotEncoder/ColumnTransformer。
def fit_model(model, tr, cols, weights=None):
    m = clone(model)
    kwargs = {}
    if weights is not None:
        key = "model__sample_weight" if isinstance(m, Pipeline) else "sample_weight"
        kwargs[key] = np.asarray(weights)
    m.fit(tr[cols], tr[Y], **kwargs)
    return m

def run(model, tr, va, cols, weights=None):
    m = fit_model(model, tr, cols, weights)
    p = m.predict(va[cols])
    return m, p, score(va[Y], p)

def report(name, y, p):
    print(f"{name}: {score(y, p):.6f}")

def time_folds(all_dates, n_folds=3, val_frac=0.1, gap=0):
    size = max(1, int(len(all_dates)*val_frac))
    first = len(all_dates)-n_folds*size
    if first <= gap:
        raise ValueError("not enough dates")
    for start in range(first, len(all_dates), size):
        yield all_dates[:start-gap], all_dates[start:start+size]


# 用于下面的残差分析，均为真正的验证集预测
m_ridge, p_ridge, sc_ridge = run(ridge, train, valid, FEATS)
m_tree, p_tree, sc_tree = run(tree, train, valid, FEATS)
report("Median baseline", valid[Y], np.full(len(valid), train[Y].median()))
report("Ridge", valid[Y], p_ridge)
report("Tree", valid[Y], p_tree)

diag = valid[[D, T, S, Y]].copy()
diag["pred"] = p_tree
diag["resid"] = diag[Y] - diag["pred"]  # 正残差代表低估
diag["ae"] = diag["resid"].abs()
diag["se"] = diag["resid"]**2
```

**验证规则**：不要在同一验证集反复选模型、调权重又将该分数称为最终 OOS。时间顺序切分验证与最终盲测；需要校准或融合时，将验证集再切成开发期和最终期。对重叠的未来收益标签，应按标签实际结束时间清除边界重叠行。

---

## 1. 不同日期分数差异很大：时间稳健性、滚动窗口

### 现象与假设

某些日期预测很好，而另一些日期完全失效。可能由于市场 regime 切换、当天目标波动增大、数据缺失、样本数变化或模型老化。不能仅凭 MAE 上升就断言信号消失：当天目标规模也可能增加。

### 诊断代码：按日期拆分误差

```python
daily = diag.groupby(D).agg(
    mae=("ae", "mean"),
    mse=("se", "mean"),
    n=(Y, "size"),
    target_abs=(Y, lambda x: x.abs().mean())
)
daily["relative_mae"] = daily["mae"] / daily["target_abs"].replace(0, np.nan)
print(daily.sort_values("mae", ascending=False).head(10))
daily[["mae", "target_abs"]].plot(title="Daily error and target magnitude")
plt.show()
```

### 解决代码：对比训练窗口与多个时间折

```python
rows = []
# 验证开发期内部的多个时间折，不碰外部开发验证集 valid
for i, (td, vd) in enumerate(time_folds(train_dates, gap=GAP)):
    va = df[df[D].isin(vd)]
    for frac in [1.0, 0.5, 0.2]:
        recent = td[-max(1, int(len(td)*frac)):]
        tr = df[df[D].isin(recent)]
        _, p, s = run(tree, tr, va, FEATS)
        rows.append({"fold": i, "history": frac, "mae": s})

window_cv = pd.DataFrame(rows)
print(window_cv.pivot(index="fold", columns="history", values="mae"))
print(window_cv.groupby("history")["mae"].agg(["mean", "std", "max"]))
```

**判断标准**：比较平均 MAE、最差折与波动程度。如果近期窗口在不同折都改善，才有证据认为旧规律不稳定。最后只在外部保留区间测试选中的窗口；若已用它诊断或筛选，另设真正的盲测集。

**答辩**：I evaluated temporal robustness rather than relying on a single aggregate validation score.

---

## 2. 不同股票表现差异很大：Local Model、分组特征

### 现象与假设

不同股票的流动性、价格尺度、波动和微观结构存在差异；也可能仅仅是高波动股票的误差天然更大。需要同时检查样本量、绝对与相对误差。

### 诊断代码

```python
by_stock = diag.groupby(S).agg(
    mae=("ae", "mean"),
    bias=("resid", "mean"),
    n=(Y, "size"),
    target_abs=(Y, lambda x: x.abs().mean())
)
by_stock["relative_mae"] = by_stock["mae"] / by_stock["target_abs"].replace(0, np.nan)
print(by_stock.sort_values("mae", ascending=False).head(10))
by_stock.sort_values("mae", ascending=False).head(20)["mae"].plot.bar()
plt.show()
```

### 解决 A：训练集分组统计量

这里用已知特征而非目标计算股票常态；不根据验证集重新拟合。

```python
COL = FEATS[0]
stock_mean = train.groupby(S)[COL].mean()
global_mean = train[COL].mean()

def add_stock_features(data):
    out = data.copy()
    out["stock_mean"] = out[S].map(stock_mean).fillna(global_mean)
    out["stock_deviation"] = out[COL] - out["stock_mean"]
    return out

tr, va = add_stock_features(train), add_stock_features(valid)
cols = FEATS + ["stock_mean", "stock_deviation"]
_, p, s = run(tree, tr, va, cols)
print("Grouped features MAE:", s)
```

### 解决 B：全局与局部模型的收缩融合

```python
p_global = pd.Series(p_tree, index=valid.index)
p_hybrid = p_global.copy()
MIN_N, SHRINK = 100, 500  # 示例阈值，开发期调整

for sid, tr_s in train.groupby(S):
    va_s = valid[valid[S] == sid]
    if len(tr_s) < MIN_N or va_s.empty:
        continue
    local = fit_model(ridge, tr_s, FEATS)
    p_local = local.predict(va_s[FEATS])
    lam = len(tr_s)/(len(tr_s)+SHRINK)  # 小样本向全局收缩
    p_hybrid.loc[va_s.index] = (1-lam)*p_global.loc[va_s.index] + lam*p_local

report("Global", valid[Y], p_global)
report("Hybrid", valid[Y], p_hybrid)
```

**注意**：新股票或小样本使用 Global；本地模型可以按行业、流动性分组，而非每只股票。若分组有意义，再比较 XGBoost/LightGBM 按组训练与全局模型。目标编码必须通过时间可用历史或 OOF 构造。

**答辩**：A global model benefits from more data, while local models may capture instrument-specific patterns. I would use partial pooling to balance bias and variance.

---

## 3. 极端样本贡献大部分损失：异常分析、稳健损失

### 现象与假设

少量极端残差主导平方损失，可能是标签错误、尺度不一致或真实尾部风险；真实极端事件通常不应删除。

### 诊断代码：损失集中度

```python
tail = diag.sort_values("se", ascending=False)
n = max(1, int(len(tail)*0.01))
print("Top 1% squared-loss share:", tail["se"].head(n).sum()/max(tail["se"].sum(), 1e-12))
print(tail.head(10))
tail_loss = tail["se"].cumsum()/max(tail["se"].sum(), 1e-12)
plt.plot(np.arange(1, len(tail)+1)/len(tail), tail_loss)
plt.xlabel("Fraction of rows, largest errors first")
plt.ylabel("Cumulative squared loss share")
plt.show()

# 按绝对目标值分箱，检查误差是不是天然随目标尺度上升
bins = pd.qcut(diag[Y].abs(), q=5, duplicates="drop")
print(diag.groupby(bins, observed=True)["ae"].agg(["mean", "size"]))
```

### 解决 A：Robust loss（模型训练目标与评估指标分开）

```python
from sklearn.ensemble import GradientBoostingRegressor

huber = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("model", GradientBoostingRegressor(loss="huber",
                 n_estimators=100, max_depth=3, random_state=0))
])
absolute = HistGradientBoostingRegressor(loss="absolute_error",
                                        max_iter=200, early_stopping=False, random_state=0)
for name, model in [("baseline tree", tree), ("Huber", huber), ("L1 loss", absolute)]:
    _, p, s = run(model, train, valid, FEATS)
    print(name, "MAE:", s, "RMSE:", rmse(valid[Y], p))
```

Huber 在小残差区域近似 L2，大残差区域近似 L1；L1 更强调条件中位数。评估仍遵循题目主指标。对于明确证实的错误记录，可以删除并对比；不要仅因为标签值大就清洗。

### 解决 B：特征剪裁与异常标记（阈值只由训练集确定）

```python
lo, hi = train[FEATS].quantile(0.01), train[FEATS].quantile(0.99)

def clip_features(data):
    out = data.copy()
    flags = []
    for c in FEATS:
        flag = c + "_extreme"
        out[flag] = ((out[c] < lo[c]) | (out[c] > hi[c])).astype(int)
        out[c] = out[c].clip(lo[c], hi[c])
        flags.append(flag)
    return out, FEATS + flags

tr, cols = clip_features(train)
va, _ = clip_features(valid)
_, p, s = run(tree, tr, va, cols)
print("Clipping + flags MAE:", s)
```

**判断标准**：同时观察常态样本误差和真实尾部误差。若任务强调极端风险，不能仅因平均 MAE 改善就忽略尾部预测偏差。

**答辩**：I distinguish measurement errors from genuine extreme events and test robust objectives without removing economically meaningful observations.

---

## 4. 目标存在显著自相关：Lag、Rolling、Persistence

### 现象与假设

过去的高波动可能持续到未来；收益率也可能呈现短期反转或自相关。对于重叠标签，自相关可能仅来自共同的未来窗口，不能直接证明可交易预测能力。

### 诊断代码

```python
# 只检查训练期：每只股票内部计算序列自相关
ordered = train.sort_values([S, D, T])
acf = pd.DataFrame({
    lag: ordered.groupby(S)[Y].apply(lambda s: s.autocorr(lag))
    for lag in [1, 2, 5, 10]
})
print(acf.describe())
acf.mean().plot.bar(title="Mean autocorrelation across stocks")
plt.show()
```

### 解决 A：只使用已知输入列做 lag/rolling（最安全）

```python
COL = FEATS[0]
out = df.sort_values([S, D, T]).copy()
# 日内策略：不跨交易日；若需跨日，将 group 改为 [S]
g = out.groupby([S, D])[COL]
out["x_lag1"] = g.shift(1)
out["x_lag5"] = g.shift(5)
out["x_diff1"] = out[COL] - out["x_lag1"]
out["x_roll_mean5"] = g.transform(lambda x: x.shift(1).rolling(5, min_periods=2).mean())
out["x_roll_std5"] = g.transform(lambda x: x.shift(1).rolling(5, min_periods=2).std())
cols = FEATS + ["x_lag1", "x_lag5", "x_diff1", "x_roll_mean5", "x_roll_std5"]
tr = out[out[D].isin(train_dates)]
va = out[out[D].isin(valid_dates)]
_, p, s = run(tree, tr, va, cols)
print("Lag/Rolling MAE:", s)
```

这里的 shift(1) 确保滚动统计只包含过去输入。若当前输入也在预测时可用，可以不 shift。transform 避免 groupby.rolling 产生 MultiIndex 后赋值错位。若数据采样不等间隔，5 行不一定代表 5 分钟。

### 解决 B：Persistence Baseline

对于 ORV，直接使用当前已知窗口的 RV 预测下一窗口 RV。如果标签本身延迟可见，必须确认标签发布时刻；禁止直接将未来标签当作当前特征。

```python
# 仅示例：FEATS[0] 假设是与 target 同单位的已观测状态。
# ORV 中应明确设成上一窗口已实现的波动率，而非任意特征。
observed_state = FEATS[0]
p_persist = valid[observed_state].fillna(train[observed_state].median())
report("Persistence (if same units)", valid[Y], p_persist)
```

若使用历史 target 构造特征，应按照真实 label_available_time 做 asof join 或延迟更新；固定行 shift 只有在确定每行间隔与标签延迟后才成立。

**答辩**：I would first test persistence, then evaluate whether the additional lag and rolling features provide incremental predictive power.

---

## 5. 股票之间高度联动：横截面特征、聚类、KNN

### 现象与假设

个股表现可能由共同市场状态和个股偏离共同决定。不依赖行业标签也能识别相似标的。

### 诊断代码：训练期的股票相关矩阵

```python
COL = FEATS[0]
# 用已知收益变化或 RV 等有经济意义的特征，非任意价格水平
panel = train.pivot(index=[D, T], columns=S, values=COL)
corr = panel.corr(min_periods=10)
print(corr.iloc[:5, :5])
plt.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
plt.colorbar()
plt.title("Instrument correlation (training only)")
plt.show()
```

### 解决 A：截面均值、偏离、Rank

前提：预测时同一 (date_id, time_id) 的所有股票特征都已经可获得。若逐行到达，不能偷看尚未到达的同一批数据。

```python
def add_cs(data):
    out = data.copy()
    g = out.groupby([D, T])[COL]
    out["market_mean"] = g.transform("mean")
    out["market_std"] = g.transform("std")
    out["relative"] = out[COL] - out["market_mean"]
    out["cs_z"] = out["relative"] / out["market_std"].replace(0, np.nan)
    out["cs_rank"] = g.rank(pct=True)
    out["cs_z"] = out["cs_z"].replace([np.inf, -np.inf], np.nan)
    return out

tr, va = add_cs(train), add_cs(valid)
cols = FEATS + ["market_mean", "market_std", "relative", "cs_z", "cs_rank"]
_, p, s = run(tree, tr, va, cols)
print("Cross-sectional MAE:", s)
```

### 解决 B：历史相关性确定同类股票（KNN）

仅训练集确定邻居；计算当前时刻同类股票的已知特征，不使用邻居的未来 target。

```python
neighbors = {}
for sid in corr.columns:
    candidates = corr[sid].drop(index=sid).dropna()
    neighbors[sid] = candidates.nlargest(5).index.to_list()

def add_peer_mean(data):
    out = data.copy()
    p = out.pivot(index=[D, T], columns=S, values=COL)
    peer = pd.DataFrame(index=p.index, columns=p.columns, dtype=float)
    for sid in p.columns:
        ns = [s for s in neighbors.get(sid, []) if s in p.columns]
        peer[sid] = p[ns].mean(axis=1) if ns else p.mean(axis=1)
    table = peer.stack().rename("peer_mean").reset_index()
    out = out.merge(table, on=[D, T, S], how="left")
    out["peer_deviation"] = out[COL] - out["peer_mean"]
    return out

tr, va = add_peer_mean(train), add_peer_mean(valid)
_, p, s = run(tree, tr, va, FEATS + ["peer_mean", "peer_deviation"])
print("Peer features MAE:", s)
```

### 解决 C：按相关性聚类

```python
from sklearn.cluster import KMeans

# 每只股票以其对所有股票的相关系数为表征
cluster = KMeans(n_clusters=min(5, len(corr)), n_init=10, random_state=0)
labels = pd.Series(cluster.fit_predict(corr.fillna(0)), index=corr.index)

def add_cluster(data):
    out = data.copy()
    out["cluster"] = out[S].map(labels).fillna(-1)
    g = out.groupby([D, T, "cluster"])[COL]
    out["cluster_mean"] = g.transform("mean")
    out["cluster_rel"] = out[COL] - out["cluster_mean"]
    return out

tr, va = add_cluster(train), add_cluster(valid)
_, p, s = run(tree, tr, va, FEATS + ["cluster_mean", "cluster_rel"])
print("Cluster features MAE:", s)
```

**进一步思路（ORV 冠军）**：把每个已发生的市场时刻表示为整个股票截面的向量，将历史状态存入 NearestNeighbors。对于新时点，在其之前可用的历史窗口寻找相似市场状态，再聚合已知 RV、成交量或 spread；标准化和邻居索引只能用当时可用数据。不要在整张包含未来时刻的矩阵上搜索。

**答辩**：I separate common market conditions from instrument-specific deviations and exploit cross-sectional relationships using information available at prediction time.

---

## 6. 特征分布随时间改变：Adversarial Validation、Rank

### 现象与假设

训练期/未来期的特征分布不同，可能是市场状态、数据源或单位变化（covariate shift）；即使特征分布稳定，条件映射也可能漂移（concept drift）。

### 诊断 A：统计量随日期变化

```python
shift = pd.DataFrame({
    "train_mean": train[FEATS].mean(),
    "valid_mean": valid[FEATS].mean(),
    "train_std": train[FEATS].std(),
    "valid_std": valid[FEATS].std(),
    "train_missing": train[FEATS].isna().mean(),
    "valid_missing": valid[FEATS].isna().mean()
})
shift["mean_shift_z"] = (shift["valid_mean"]-shift["train_mean"])/shift["train_std"].replace(0, np.nan)
print(shift.sort_values("mean_shift_z", key=abs, ascending=False))
df.groupby(D)[FEATS[0]].mean().plot(title="Feature mean over dates")
plt.show()
```

### 诊断 B：Adversarial Validation

用分类器区分早期和晚期。日期 ID、未来目标不做分类特征，否则答案过于显然。按日期分组 CV 避免同一天同时进入分类训练/验证。

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score

adv = pd.concat([train.assign(domain=0), valid.assign(domain=1)], ignore_index=True)
clf = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("model", RandomForestClassifier(n_estimators=50, max_depth=5,
                                     class_weight="balanced", random_state=0, n_jobs=-1))
])
# 需要两类各有足够日期；日期少时减少 folds
cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=0)
auc = cross_val_score(clf, adv[FEATS], adv["domain"],
                      groups=adv[D], cv=cv, scoring="roc_auc")
clf.fit(adv[FEATS], adv["domain"])
print("Adversarial AUC:", auc, "mean:", np.nanmean(auc))
print(pd.Series(clf.named_steps["model"].feature_importances_,
                index=FEATS).sort_values(ascending=False))
```

AUC 约 0.5 表示该分类器难以区分两期；高 AUC 提示分布漂移，不等同于特征没用。此段默认把 valid 当作诊断开发期；若需要保留盲测，则用开发期间的两个时间段替代 train/valid。

### 解决：截面相对化（仅在同期完整可见时）

```python
def rank_features(data):
    out = data.copy()
    g = out.groupby([D, T])
    cols = []
    for c in FEATS:
        name = c + "_rank"
        out[name] = g[c].rank(pct=True)
        cols.append(name)
    return out, cols

tr, rank_cols = rank_features(train)
va, _ = rank_features(valid)
for cols in [FEATS, rank_cols, FEATS + rank_cols]:
    _, p, s = run(tree, tr, va, cols)
    print(cols, s)
```

若没有截面结构，可以尝试因果 rolling z-score，或者使用训练期拟合的 log1p（正偏非负特征）、RobustScaler；不使用整个未来验证集的均值和方差拟合变换。

**答辩**：Adversarial validation helps identify distribution changes. I would assess whether rank-based features are more stable, rather than automatically dropping drifting variables.

---

## 7. 预测整体偏高或偏低：Calibration

### 现象与假设

一个模型即使能够预测相对顺序，也可能在数值上系统性低估/高估，或者预测幅度过小。数据清洗、正则化以及分布变化均可能导致这种现象。

### 诊断代码：偏差和分箱校准

```python
print("Mean residual:", diag["resid"].mean())
print("Pred mean / true mean:", diag["pred"].mean(), diag[Y].mean())
bucket = pd.qcut(diag["pred"], 10, duplicates="drop")
cal = diag.groupby(bucket, observed=True).agg(
    actual=(Y, "mean"), prediction=("pred", "mean"), n=(Y, "size")
)
print(cal)
plt.scatter(cal["prediction"], cal["actual"])
a = min(cal["prediction"].min(), cal["actual"].min())
b = max(cal["prediction"].max(), cal["actual"].max())
plt.plot([a,b], [a,b], "--")
plt.xlabel("Mean prediction")
plt.ylabel("Mean actual")
plt.show()
```

### 解决：使用开发期校准，后半段检验

```python
# 实际项目优先用 OOF 或专门 calibration set。
# 这里先把 valid 按日期分为前后两半。
vdates = sorted(valid[D].unique())
cal_mask = valid[D].isin(vdates[:len(vdates)//2]).to_numpy()
assert cal_mask.any() and (~cal_mask).any()

yc = valid[Y].to_numpy()[cal_mask]
pc = p_tree[cal_mask]
yt = valid[Y].to_numpy()[~cal_mask]
pt = p_tree[~cal_mask]

# MAE 下最优常数偏移是残差中位数
offset = np.median(yc-pc)
report("Raw", yt, pt)
report("MAE offset", yt, pt+offset)

# 无截距的 MSE 最优缩放系数（仅用于 MSE/RMSE；非 MAE 最优）
scale = np.dot(yc, pc)/max(np.dot(pc, pc), 1e-12)
print("RMSE raw:", rmse(yt, pt), "scaled:", rmse(yt, scale*pt))
```

若主指标为 MAE，可在校准集对缩放系数小范围网格搜索，也可以用 QuantileRegressor 拟合中位数校准。对 RMSLE 应在 log1p 空间匹配损失；对 RMSPE 使用相对误差对应的权重。不能将同一校准集上的改善作为最终 OOS 证据。

**答辩**：Calibration addresses systematic bias in the predictions. I estimate the correction on a separate calibration period and verify it on unseen data.

---

## 8. Ridge 与 LightGBM 表现接近：线性结构、残差诊断

### 现象与假设

可能信号主要为线性，可能非线性模型欠拟合，或非线性确实存在但当前特征不足。不能仅凭分数接近断言数据是线性的。

### 诊断代码

```python
print("Ridge MAE:", sc_ridge, "Tree MAE:", sc_tree)
print("Prediction correlation:", np.corrcoef(p_ridge, p_tree)[0,1])
r = valid.copy()
r["resid"] = r[Y]-p_ridge
print(r[FEATS].corrwith(r["resid"]).sort_values(key=abs, ascending=False))
# 检查特征不同区间的残差均值（非线性可能在相关系数为 0 时仍存在）
q = pd.qcut(r[FEATS[0]], 10, duplicates="drop")
print(r.groupby(q, observed=True)["resid"].agg(["mean", "size"]))
```

### 解决 A：构造少量非线性和交互特征

```python
from sklearn.preprocessing import PolynomialFeatures
poly_ridge = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale1", StandardScaler()),
    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
    ("scale2", StandardScaler()),
    ("model", Ridge(alpha=10))
])
# 只选较少特征，避免 O(p^2) 扩张
cols = FEATS[:min(10, len(FEATS))]
for name, model in [("linear", ridge), ("quadratic", poly_ridge)]:
    _, p, s = run(model, train, valid, cols)
    print(name, s)
```

### 解决 B：用 Ridge 的样本外残差训练第二阶段模型

```python
# 开发期按时间切成 base_train / residual_train；不直接使用训练拟合残差。
sep = max(1, int(len(train_dates)*0.7))
base_tr = train[train[D].isin(train_dates[:sep])]
res_tr = train[train[D].isin(train_dates[sep:])].copy()
base = fit_model(ridge, base_tr, FEATS)
res_tr[Y] = res_tr[Y] - base.predict(res_tr[FEATS])
res_model = fit_model(tree, res_tr, FEATS)

p_base = base.predict(valid[FEATS])
p_two = p_base + res_model.predict(valid[FEATS])
report("Two-stage base", valid[Y], p_base)
report("Base + residual", valid[Y], p_two)
```

更正式可使用前向 OOF 残差。第二阶段不得用基模型在训练集的拟合程度制造虚假增量。保留基模型和两阶段模型的真正样本外表现，同时也与使用全部训练数据的原 Ridge 比较。

**答辩**：Similar scores do not establish linearity. I would examine residual predictability and test whether nonlinear or interaction terms add independent information.

---

## 9. 训练分数好而验证分数差：过拟合、泄漏、复杂度

### 现象与假设

训练集误差低，但样本外表现差。可能是模型记忆训练噪声、存在分布变化、时间切分不正确、特征泄漏或样本重复造成的偏差。

### 诊断代码

```python
print("Train MAE:", score(train[Y], m_tree.predict(train[FEATS])))
print("Valid MAE:", sc_tree)
print("Generalization gap:", sc_tree-score(train[Y], m_tree.predict(train[FEATS])))
print("Duplicate keys:", df.duplicated([D, T, S]).sum())
print("Suspicious feature correlations:")
print(train[FEATS].corrwith(train[Y]).abs().sort_values(ascending=False).head(10))
```

### 解决 A：控制树复杂度，比较学习曲线

```python
rows = []
# sklearn 版本通用，不依赖 LightGBM 参数
for leaves in [7, 15, 31, 63]:
    for iters in [100, 300]:
        model = HistGradientBoostingRegressor(
            max_leaf_nodes=leaves, max_iter=iters,
            learning_rate=0.05, min_samples_leaf=30,
            l2_regularization=1.0, early_stopping=False, random_state=0
        )
        m, p, s = run(model, train, valid, FEATS)
        rows.append({"leaves": leaves, "iters": iters,
                     "train": score(train[Y], m.predict(train[FEATS])),
                     "valid": s})
results = pd.DataFrame(rows)
print(results.sort_values("valid"))
```

LightGBM 对应调低 num_leaves/max_depth，增大 min_child_samples/reg_lambda，减少 boosting rounds；用独立开发集 early stopping。学习曲线不仅看 boosting rounds，也可比较不同训练数据量。

### 解决 B：特征组消融

```python
# 把危险字段填到 suspect；这里默认空，按题目修改
suspect = []
safe = [c for c in FEATS if c not in suspect]
if safe:
    _, p, s = run(tree, train, valid, safe)
    print("Without suspect features:", s)
```

### 泄漏排查清单

- 是否按真实时间切分，且重叠未来标签已 purge？
- scaler、填补、特征筛选、聚类是否仅在训练期 fit？
- 是否使用未来数据的 rolling、center=True、bfill、全样本统计？
- 特征的实际到达时间是否早于或等于预测时点？
- 目标编码是否使用时间合法的历史/OOF？
- 面板横截面是否在预测时整批可见？
- 是否重复使用同一个验证集筛选数百种方案？

**答辩**：Before adding regularization, I would audit the validation protocol and feature availability. A large generalization gap is a symptom rather than a definitive diagnosis.

---

## 10. 两个模型分数相近但残差不同：Ensemble

### 现象与假设

不同算法可能对不同结构敏感。残差互补意味着融合可能提高稳定性，但低相关不保证融合后的偏差或目标指标一定改善。

### 诊断与解决代码

```python
err = pd.DataFrame({
    "ridge": valid[Y].to_numpy()-p_ridge,
    "tree": valid[Y].to_numpy()-p_tree
})
print("Residual correlation:\n", err.corr())
plt.scatter(err["ridge"], err["tree"], alpha=0.25, s=8)
plt.xlabel("Ridge residual")
plt.ylabel("Tree residual")
plt.show()

# 在验证前半段选权重，后半段评估。
vdates = sorted(valid[D].unique())
mask = valid[D].isin(vdates[:len(vdates)//2]).to_numpy()
assert mask.any() and (~mask).any()
y = valid[Y].to_numpy()
rows = []
for w in np.linspace(0, 1, 11):
    p = w*p_ridge+(1-w)*p_tree
    rows.append((w, score(y[mask], p[mask])))
best_w = min(rows, key=lambda x: x[1])[0]
p_blend = best_w*p_ridge + (1-best_w)*p_tree

print("Selected Ridge weight:", best_w)
for name, p in [("Ridge", p_ridge), ("Tree", p_tree), ("Blend", p_blend)]:
    report(name, y[~mask], p[~mask])
```

线性融合常常足够。Stacking 应使用每个基模型严格 OOF 预测作为二阶段输入，再以独立的时间段评估，不可直接拿训练拟合值训练 meta model。若融合只改善某一折，需进一步检验其稳健性。

**答辩**：I examine residual complementarity instead of choosing ensemble members solely by individual validation scores.

---

## 11. 旧数据加入后分数降低：Non-stationarity、样本加权

### 现象与假设

更长历史降低了表现，可能因为早期的数据质量、特征尺度和市场结构变化。也可能只是最新窗口恰巧适应某次验证，所以需要多折比较。

### 解决 A：时间衰减权重（近期样本更重要）

```python
# 日期序号距离，而非简单假设 date_id 的数字单位是自然日
positions = {d: i for i, d in enumerate(train_dates)}
age = train[D].map(positions).max() - train[D].map(positions)
for half_life in [20, 60, 120, np.inf]:
    weights = np.ones(len(train)) if np.isinf(half_life) else 2**(-age.to_numpy()/half_life)
    # 归一化使平均权重为 1；对 Ridge 等正则化模型尤其有用
    weights = weights / weights.mean()
    _, p, s = run(tree, train, valid, FEATS, weights)
    print("half_life:", half_life, "MAE:", s)
```

样本权重如果是题目指定的评价权重，例如 Jane Street 的 weight，应将其与时间权重的组合视作候选训练方案；评价始终使用题目原始权重。优化 RMSPE 时平方误差的对应权重为 1/y²，但仅适用于目标不为零且遵守题目处理规则。

### 解决 B：前向回测比较静态、窗口与衰减

```python
rows = []
for i, (td, vd) in enumerate(time_folds(train_dates, gap=GAP)):
    tr = df[df[D].isin(td)].copy()
    va = df[df[D].isin(vd)].copy()
    recent_d = td[-max(1, len(td)//2):]
    recent = tr[tr[D].isin(recent_d)]
    age_map = {d: len(td)-1-j for j, d in enumerate(td)}
    w = 2**(-tr[D].map(age_map).to_numpy()/60)
    w = w/w.mean()
    for name, tr_i, weights in [("Full", tr, None),
                                ("Recent", recent, None),
                                ("Decay", tr, w)]:
        _, p, s = run(tree, tr_i, va, FEATS, weights)
        rows.append({"fold": i, "method": name, "mae": s})
print(pd.DataFrame(rows).pivot(index="fold", columns="method", values="mae"))
```

**进阶：在线学习**。如果系统每天提供上一日已成熟的标签，可以用 SGDRegressor.partial_fit 或神经网络梯度更新；必须模拟真实到达顺序，并始终先预测，再使用已经发布的标签更新。当前标准 Ridge / LightGBM 不使用 partial_fit，通常采用定期重训或窗口重训。

**答辩**：I treat training history length as a research parameter. Recency weighting can balance estimation variance against the risk of stale relationships.

---

## 12. 汇报组织：从发现到结论

每项实验建议保留同样的训练/验证切分、目标指标、随机种子，并一次改变一个特征组或策略。

| 实验 | 假设 | 操作 | 观察证据 | 决策 |
|---|---|---|---|---|
| Baseline | 简单模型可预测 | Median / Ridge | 样本外分数 | 基准 |
| Feature A | 市场共性有价值 | 横截面均值/Rank | 增量分数 | 保留/放弃 |
| Feature B | 状态具有持续性 | rolling / lag | 时间折一致性 | 保留/放弃 |
| Model | 非线性有价值 | Ridge → tree | 样本外改进与残差 | 选取 |
| Robustness | 不同 regime 稳定 | 分日/分股票 | 最差折与误差分布 | 风险提示 |
| Calibration | 系统性高低估 | 开发期拟合偏移 | 独立期指标 | 采用/放弃 |

建议图表：
1. Target distribution 与缺失率。
2. 模型/特征组分数对比。
3. 按日期与标的误差。
4. 实际值 vs 预测值（分箱校准）。
5. 残差分布及相关性。

报告中区分 **观察结果**、**可能解释** 与 **后续实验**。例如：“近期数据验证分数较高”是观察，“旧规律失效”是待验证假设，“多折对比、衰减权重”是实验设计。

### 来源与进一步阅读（研究思想，代码为通用改写）

- Optiver ORV 冠军：<https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/274970>
- ORV 冠军消融实验：<https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/302626>
- Jane Street 第 8 名：<https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/writeups/evgeniia-grigoreva-private-lb-8th-solution>
- ASHRAE 第二名：<https://www.kaggle.com/competitions/ashrae-energy-prediction/writeups/cha0s-2nd-place-solution>

**提醒：这里不复刻比赛中可能依赖数据泄漏的技巧。所有特征和模型选择均应满足实际预测时点的信息约束。**
