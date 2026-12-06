# 通用数据研究手册：方法论、模型库与可复用 Python 模板

> 适用：静态表格、回归、二分类、多分类、时间序列、面板数据、多源事件数据。
>
> 用途：学习、独立练习以及允许使用外部资料的研究任务。若某项考核限制 AI、外部协助或自备资料，应遵守规则，仅在考核前学习，不在考核中查阅或使用本手册。
>
> 所有代码均为通用模板，不包含任何公司的题目、数据、标识或私有实验结果。示例参数只是起点，不是已经验证的最优参数。

## 快速索引

| 模块 | 用途 |
|---|---|
| 1. 研究方法论 | 从问题定义到研究结论 |
| 2. 初始化、数据审计与 EDA | 快速理解未知数据 |
| 3. 划分数据与防泄漏 | IID、分组、时序、purge |
| 4. 通用特征处理 Pipeline | 数值、OneHot、序数、缺失、缩放 |
| 5. 特征工程工具箱 | 交互、降维、滚动、对齐、截面 |
| 6. 模型模块库 | 回归、分类、树、线性、核、神经网络、时间序列 |
| 7. 统一评价、交叉验证和调参 | 公平比较、OOF、选模 |
| 8. 进阶研究方法 | 消融、负对照、统计检验、漂移、校准 |
| 9. 结果展示、特征重要性 | 图表、误差归因、复现 |
| 10. 11 类现象与处理模板 | 按症状选择实验（独立面板数据模块） |

阅读方式：先看 1–3；静态表格使用 4–9；如果任务具有时间和实体维度，继续参考第 5 节和第 10 节。代码不是要求全部执行的单一脚本，每节说明其输入变量和适用条件。

## 1. 研究方法论

### 1.1 拿到数据的前十分钟

先回答：

1. 一行代表什么？实体、事件、时间窗口还是独立样本？
2. Y 是什么，什么时候产生、什么时候可知？是预测、估计还是离线重建？
3. X 的每列在决策时是否已知？单位、数据来源、更新频率是否明确？
4. 是否存在时间依赖、组内重复、同一实体出现多次？
5. 最终应用面对新时期、新实体还是同分布新样本？
6. 指标是什么？是否有样本权重、分组权重、尾部或成本约束？

| 数据类型 | 基线 | 验证优先考虑 | 特征方向 |
|---|---|---|---|
| 静态表格回归 | 均值或中位数、Ridge | KFold（独立样本） | 数值、OneHot、非线性、交互 |
| 静态分类 | 类别先验、Logistic | StratifiedKFold | 类别、数值、缺失标记 |
| 单序列预测 | Persistence、季节朴素 | 前向时间划分 | Lag、Rolling、周期、分解 |
| 面板数据 | 全局/分组基线 | 时间块或实体组划分 | 组内标准化、截面和历史 |
| 异步事件数据 | 可解释规则 | 事件组或前向划分 | As-of join、事件间距、状态转换 |
| 离线重建 | 规则或线性模型 | 独立时期/事件分组 | 前后文（仅题目明确允许） |
| 无监督探索 | 原始分布 | 稳定性、解释性 | PCA、聚类、异常检测 |

### 1.2 通用研究实验链

| 阶段 | 典型操作 | 结论要回答的问题 |
|---|---|---|
| 目标 | 确定损失、评估对象 | 优化目标是否等于最终用途？ |
| 审计 | 缺失、重复、异常、时间、单位、覆盖率 | 数据可靠性有哪些风险？ |
| EDA | 分布、相关、分组、分箱、时序 | 有何结构性发现？ |
| 基线 | 常数、规则、线性 | 复杂模型是否有必要？ |
| 特征实验 | 固定模型逐组加入特征 | 新信息还是新表达？ |
| 模型实验 | 固定特征、切分和指标 | 复杂模型有无增量？ |
| 稳健性 | 均值、最差折、方差、子组 | 改进是否可重复？ |
| 机制 | 控制变量、负对照、残差 | 与简单解释相比是否有增量？ |
| 交付 | 冻结参数、留出评估、图表 | 如何复现，何时失效？ |

三条经验：
- 单次验证最高分不一定最优；稳定性比孤立峰值更重要。
- 大量尝试之后的最佳值可能受到多重检验与选择偏差影响；保留失败实验并限制继续搜索。
- 新特征不等于新信息，新模型不等于独立预测能力，预测改善不等于实际效用改善。

### 1.3 时间预算（示例：5–6 小时独立项目）

| 任务 | 比例 | 优先输出 |
|---|---:|---|
| 定义、审计、划分 | 15% | 数据质量表、验证协议 |
| EDA | 15% | 2–4 个明确发现 |
| 基线与 Pipeline | 20% | 可运行基线 |
| 特征与模型实验 | 25% | 公平比较表、消融 |
| 诊断与稳健性 | 15% | 残差、子组、稳定性 |
| 汇报整理 | 10% | 结论、限制、复现步骤 |

时间不足时保证基线、独立验证、误差分析和可解释的结论；不应为了复杂模型牺牲这些工作。

## 2. 初始化、数据审计与 EDA

### 2.1 环境和常量

以下基础模板兼顾较旧的 Python / scikit-learn 环境：避免 Python 3.9+ 类型语法；OneHotEncoder 兼容新旧参数；第三方库均可选。旧环境中先通过实际包版本和导入检查确定支持情况，不假定每个 API 都可用。

```python
import sys, time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, RobustScaler, OneHotEncoder
from sklearn.model_selection import (train_test_split, KFold, GroupKFold,
                                     StratifiedKFold, TimeSeriesSplit, GridSearchCV)
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             accuracy_score, balanced_accuracy_score, roc_auc_score,
                             log_loss, f1_score, brier_score_loss)
SEED = 42
print(sys.version)
import sklearn
print("sklearn:", sklearn.__version__)

# 替换为实际输入；每行唯一索引，避免 OOF 赋值错位
# df = pd.read_csv("train.csv").reset_index(drop=True)
# test = pd.read_csv("test.csv").reset_index(drop=True)
TARGET = "target"
ID_COLS = ["id"]                    # 不存在的字段自动忽略
TIME_COL = "time"                   # 无时序时可设为 None
GROUP_COL = "entity"                # 无分组时可设为 None
TASK = "regression"                 # regression / classification
METRIC = "mae"                      # mae / rmse / rmspe / r2 / r2_zero / accuracy / balanced_accuracy / auc / logloss
```

### 2.2 数据审计

```python
def audit(data):
    rows = pd.DataFrame({
        "dtype": data.dtypes.astype(str),
        "missing": data.isna().sum(),
        "missing_pct": data.isna().mean() * 100,
        "unique": data.nunique(dropna=True)
    })
    n = data.select_dtypes(include=np.number)
    rows["inf"] = np.isinf(n).sum().reindex(rows.index).fillna(0).astype(int)
    print("shape:", data.shape, "duplicate rows:", data.duplicated().sum())
    return rows.sort_values("missing_pct", ascending=False)

# display(audit(df))
# display(df.describe(include="all").T)
# display(audit(test))
# print(df.duplicated(["entity", "time"]).sum()) # 仅当此键理论上唯一
```

| 观察 | 不要直接做 | 正确处理 |
|---|---|---|
| 缺失率 99% | 立即删除 | 区分结构缺失、信息缺失、有意义稀有事件，做消融 |
| 数值为 0 | 全部当缺失 | 区分真实零与错误占位 |
| 类别为数字 | 全部当连续变量 | 按语义决定 OneHot、序数或数值 |
| 重复键 | 批量删除 | 同时刻多事件可能真实存在，保留稳定原始顺序 |
| 离群点 | 统一按 3σ 删除 | 核实单位、逻辑与真实尾部；训练期确定剪裁阈值 |
| ID 高基数 | 一律转数字 | 排除纯标识；若确实表达实体信息，验证新实体泛化 |
| 时间缺口 | 直接 bfill | 禁止使用未来填补；区分无事件与采集失败 |
| 非法数值 | 静默修改 | 记录原因和影响，核实后确定规则 |

```python
def numeric_clean(data, columns):
    out = data.copy()
    out[columns] = out[columns].replace([np.inf, -np.inf], np.nan)
    return out

# 明确结构缺失的字段才能使用以下方法
# df["facility_type"] = df["facility_type"].fillna("Absent")
# df["facility_area"] = df["facility_area"].fillna(0)
# 缺失指示变量：
# df["measurement_missing"] = df["measurement"].isna().astype(int)
```

### 2.3 EDA：分布、相关、分组与分箱

只使用开发集做依赖标签的 EDA。可先运行第 3 节生成 dev，之后使用下列代码；盲测集的标签不进入图表或实验选择。

```python
def eda(data, target, numeric_cols):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    data[target].hist(bins=40, ax=ax[0])
    ax[0].set_title("Target distribution")
    data.isna().mean().nlargest(15).sort_values().plot.barh(ax=ax[1])
    ax[1].set_title("Missing fraction")
    plt.tight_layout(); plt.show()

    corr = data[numeric_cols + [target]].corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=90)
    ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns)
    fig.colorbar(im); plt.tight_layout(); plt.show()
    return pd.DataFrame({
        "pearson": data[numeric_cols].corrwith(data[target]),
        "spearman": data[numeric_cols].corrwith(data[target], method="spearman")
    }).sort_values("spearman", key=abs, ascending=False)

def quantile_table(data, feature, target, q=10):
    bucket = pd.qcut(data[feature], q, duplicates="drop")
    return data.groupby(bucket, observed=True)[target].agg(["size", "mean", "median", "std"])

# print(quantile_table(dev, "x1", TARGET))
# print(dev.groupby("category")[TARGET].agg(["size","mean","median","std"]))
# print(dev.groupby(dev["x1"].isna())[TARGET].agg(["size","mean","std"]))
```

Pearson 衡量线性关系，Spearman 衡量单调排序关系。零相关不代表独立；高相关不代表因果。分箱表可检验非线性、阈值、U 型关系和尾部效应。

## 3. 数据划分、验证与信息边界

### 3.1 划分决策

- 独立同分布样本：随机训练/验证，分类按标签分层。
- 重复实体：如果目标是预测新实体，整个实体不能跨训练/验证。
- 未来预测：必须按真实日期/时间排序；不假设匿名编号天然按时间递增。
- 同一时间截面的面板：整块时间共同进入训练或验证。
- 标签窗口有重叠：以实际标签可用时间清除跨越验证边界的训练行（purge）。
- 盲测先留出，开发期内部调参。测试数据有外部提供的另行保留。
- 下列 time 模式要求时间字段已转换为可比较真实时间或已确认具有顺序的数值；不要用字符串字典序假装日期顺序。

```python
def holdout_split(data, mode="iid", target="target", time_col=None,
                  group_col=None, classification=False, frac=0.2,
                  label_end=None):
    if mode == "time":
        times = np.sort(data[time_col].dropna().unique())
        cut = int(len(times)*(1-frac))
        assert 0 < cut < len(times)
        boundary = times[cut]
        train_mask = data[time_col] < boundary
        if label_end is not None:
            train_mask &= data[label_end].notna() & (data[label_end] < boundary)
        return data.loc[train_mask].copy(), data.loc[data[time_col] >= boundary].copy()
    if mode == "group":
        from sklearn.model_selection import GroupShuffleSplit
        a, b = next(GroupShuffleSplit(n_splits=1, test_size=frac,
                                      random_state=SEED).split(data, groups=data[group_col]))
        return data.iloc[a].copy(), data.iloc[b].copy()
    return train_test_split(data, test_size=frac, random_state=SEED,
                            stratify=data[target] if classification else None)

def make_folds(data, mode="iid", target="target", time_col=None,
               group_col=None, classification=False, n_splits=3,
               label_end=None, gap=0):
    """输出行位置索引；time 的 gap 单位为不同时间块数。"""
    if mode == "time":
        assert data[time_col].notna().all()
        times = np.sort(data[time_col].unique())
        for a, b in TimeSeriesSplit(n_splits=n_splits, gap=gap).split(times):
            boundary = times[b[0]]
            mask = data[time_col].isin(times[a])
            if label_end is not None:
                mask &= data[label_end].notna() & (data[label_end] < boundary)
            tr = np.flatnonzero(mask)
            va = np.flatnonzero(data[time_col].isin(times[b]))
            if not len(tr) or not len(va):
                raise ValueError("empty temporal fold")
            yield tr, va
    elif mode == "group":
        # 小样本分类要确认每折包含全部需要的类别
        yield from GroupKFold(n_splits=n_splits).split(data, data[target], data[group_col])
    else:
        cv = (StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
              if classification else KFold(n_splits=n_splits, shuffle=True, random_state=SEED))
        yield from cv.split(data, data[target])

# ===== 运行前选择 =====
# MODE = "iid"                 # 或 group / time
# END = None                  # 或 "label_available_time"
# df = df.dropna(subset=[TARGET]).reset_index(drop=True)
# dev, final = holdout_split(df, MODE, TARGET, TIME_COL, GROUP_COL,
#                            TASK=="classification", label_end=END)
# dev, final = dev.reset_index(drop=True), final.reset_index(drop=True)
# folds = list(make_folds(dev, MODE, TARGET, TIME_COL, GROUP_COL,
#                         TASK=="classification", label_end=END))
# 只在开发集做特征选择、调参、校准。final 只在配置冻结后评估一次。
```

### 3.2 防泄漏检查

- 训练折 fit 填补、标准化、剪裁、PCA、编码、特征选择；验证折只 transform。
- 对时间序列，不使用 centered rolling、未来观测、错误的 nearest join 或全期间标准化。
- 标签发布晚于预测时点时，简单 shift 一行并不等于合法历史标签。
- 预测时预测对象全集同时可见，才允许构造同一截面的均值、排名。
- 离线重建与实时预测不同：若后续无标签事件仅离线可见，不能将这类模型解释为实时可部署。
- 即使没有直接使用测试标签，反复使用验证结果选策略也会产生 data snooping。

## 4. 混合 dtype 的通用 Pipeline

### 4.1 特征语义与编码

| 特征 | 方法 | 何时使用 |
|---|---|---|
| 连续数值 | median impute + StandardScaler | 线性、KNN、SVM、MLP |
| 重尾数值 | RobustScaler、正值 log1p、剪裁 | 检查异常后 |
| unordered category | OneHotEncoder(handle_unknown="ignore") | 地区、类型、状态 |
| ordered category | 人工顺序映射或 OrdinalEncoder | 等级、质量；不可乱排序 |
| 高基数类别 | 频率编码、OOF/历史 Target Encoding | 有足够样本且验证合法 |
| 日期 | 月、星期、小时、周期 sin/cos | 周期性 |
| ID / 结果字段 | 排除或经过验证的实体特征 | 防止泄漏 |

```python
def onehot(dense=True):
    # sklearn >=1.2 使用 sparse_output；旧版本使用 sparse
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=not dense)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=not dense)

def prepare_columns(train, features, categories=None):
    cats = list(categories) if categories is not None else [
        c for c in features if not pd.api.types.is_numeric_dtype(train[c])]
    nums = [c for c in features if c not in cats]
    return nums, cats

def clean_schema(data, nums, cats):
    out = data.copy()
    for c in nums:
        out[c] = pd.to_numeric(out[c], errors="coerce").replace([np.inf,-np.inf], np.nan)
    for c in cats:
        # 避免字符串与数字混合导致编码错误；保留缺失
        out[c] = out[c].map(lambda v: str(v) if pd.notna(v) else np.nan).astype(object)
    return out

def make_preprocessor(nums, cats, scale=False, dense=True, robust=False):
    steps = []
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("scale", RobustScaler() if robust else StandardScaler()))
    if nums:
        steps.append(("num", Pipeline(num_steps), nums))
    if cats:
        cat_steps = [("impute", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
                     ("onehot", onehot(dense))]
        steps.append(("cat", Pipeline(cat_steps), cats))
    return ColumnTransformer(steps, remainder="drop", sparse_threshold=0 if dense else 1)

# 示例：先运行第 3 节，显式排除纯 ID、目标、时间、标签结束时间和评估权重
# EXCLUDE = [TARGET, TIME_COL, "label_available_time", "weight"] + ID_COLS
# FEATURES = [c for c in dev.columns if c not in EXCLUDE and dev[c].notna().any()]
# NUM, CAT = prepare_columns(dev, FEATURES)
# 语义为类别的数字列，须手工加入 CAT，并从 NUM 中删除
# dev = clean_schema(dev, NUM, CAT)
# final = clean_schema(final, NUM, CAT)
```

高基数 OneHot 可能导致内存爆炸。默认 dense=True 便于 HGB、MLP 等快速复用；规模很大时改用 sparse=True 的编码（即 dense=False），并确认模型支持稀疏输入。对类别极多的字段，可选频率编码或经过验证的原生分类特征方案。部分旧版本对全缺失特征会自动删除，解释系数时要使用实际转换后的列名。

### 4.2 训练集频率编码

```python
def frequency_encode(train, other, col):
    freq = train[col].value_counts(normalize=True, dropna=False)
    a, b = train.copy(), other.copy()
    name = col + "_freq"
    a[name] = a[col].map(freq).fillna(0)
    b[name] = b[col].map(freq).fillna(0)
    return a, b
```

目标编码必须用严格 OOF 或已成熟的历史目标：不可用整个训练集目标均值直接编码自身，也不可根据验证标签重新拟合。若时间有限优先 OneHot 或频率编码。

## 5. 特征工程工具箱

### 5.1 静态数值、交互、变换与降维

```python
def safe_divide(a, b):
    return a / b.replace(0, np.nan)

def add_interactions(data, a, b):
    out = data.copy()
    out[a+"_"+b+"_sum"] = out[a] + out[b]
    out[a+"_"+b+"_ratio"] = safe_divide(out[a], out[b])
    out[a+"_"+b+"_product"] = out[a] * out[b]
    return out

# 对非负且右偏的变量，先验证 min >= 0
# df["log_x"] = np.log1p(df["x"])
# 对带正负的重尾变量，可测试 signed log
# df["signed_log"] = np.sign(df["x"])*np.log1p(np.abs(df["x"]))

from sklearn.preprocessing import PolynomialFeatures
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_regression, f_classif
from sklearn.linear_model import Ridge, LogisticRegression

# 仅数值少量特征；放在 Pipeline 内防止泄漏
poly_model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                           PolynomialFeatures(2, include_bias=False),
                           StandardScaler(), Ridge(alpha=10))
pca_model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          PCA(n_components=0.95), Ridge(alpha=10))
# k 不得超过转换后列数；onehot 很稀疏时用 TruncatedSVD 而非 dense PCA
select_model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             SelectKBest(f_regression, k=5), Ridge(alpha=10))
```

注意：对数目标转换可能改善相对误差，却不一定改善原尺度 RMSE；要按业务目标验证。二次交互数量是 O(p²)，只能对少量变量尝试。PCA 保留的是方差而不是预测信息。

### 5.2 时间序列与事件特征

```python
def add_calendar(data, col):
    out = data.copy()
    t = pd.to_datetime(out[col])
    out["hour"], out["weekday"], out["month"] = t.dt.hour, t.dt.dayofweek, t.dt.month
    out["hour_sin"] = np.sin(2*np.pi*t.dt.hour/24)
    out["hour_cos"] = np.cos(2*np.pi*t.dt.hour/24)
    return out

def add_history(data, keys, time_col, cols, windows=(1, 5, 20)):
    # keys 例如 ["entity", "date"] 表示不跨日；同时间并列需定义 stable 次序
    out = data.sort_values(keys + [time_col], kind="mergesort").copy()
    for c in cols:
        g = out.groupby(keys, sort=False)[c]
        for w in windows:
            out[f"{c}_lag{w}"] = g.shift(w)
            out[f"{c}_diff{w}"] = out[c] - out[f"{c}_lag{w}"]
            if w >= 2:
                out[f"{c}_mean{w}"] = g.transform(
                    lambda s: s.shift(1).rolling(w, min_periods=2).mean())
                out[f"{c}_std{w}"] = g.transform(
                    lambda s: s.shift(1).rolling(w, min_periods=2).std())
                out[f"{c}_z{w}"] = safe_divide(out[c]-out[f"{c}_mean{w}"], out[f"{c}_std{w}"])
        out[c+"_ewm"] = g.transform(lambda s: s.shift(1).ewm(span=10, adjust=False).mean())
    return out.sort_index()

# 用已知的 X 做历史特征，而不是未来 Y；先构造合法历史再按时间切分。
# 若预测时无法获得某些当前特征，diff、zscore 也需要延迟相应输入。
# 对不等间隔事件，w 行并不是 w 秒，使用 DatetimeIndex 后 rolling("10s") 并控制 closed。
```

其他常见特征：局部极值、窗口内计数、累积量、变异系数、距上次事件时间、状态持续时长、变化符号、二阶差分、多尺度动量、相对历史同期位置。

### 5.3 多源时间对齐、真实标签结束时刻

```python
def align_past(left, right, time_col, entity_col, tolerance=None):
    # merge_asof 要先按 on 的时间全局排序
    l = left.sort_values(time_col, kind="mergesort")
    r = right.sort_values(time_col, kind="mergesort")
    return pd.merge_asof(l, r, on=time_col, by=entity_col, direction="backward",
                         tolerance=tolerance, suffixes=("", "_source"))

# 标准例：未来 H 秒的目标，使用 t+H 之后首个有效观测（容忍度可选）。
# 具体 label 定义可能要求 as-of t+H 或先插值，必须服从实际题意。
def forward_label(data, time_col, entity, value, horizon, tolerance=None):
    left = data[[entity, time_col, value]].copy()
    left["query_time"] = left[time_col] + horizon
    right = data[[entity, time_col, value]].rename(
        columns={time_col: "label_end", value: "future_value"})
    out = pd.merge_asof(left.sort_values("query_time"), right.sort_values("label_end"),
                        left_on="query_time", right_on="label_end", by=entity,
                        direction="forward", tolerance=tolerance)
    out["target_change"] = out["future_value"] - out[value]
    return out

# 例 horizon=pd.Timedelta(minutes=5)，tolerance=pd.Timedelta(seconds=30)
```

注意：目标构造中的未来值仅用于标签；保留真实 label_end 供 purge，禁止将 future_value、label_end 当作模型输入。同时间多事件时明确到达先后和是否允许精确匹配；跨自然日或 session 是否允许必须明确。上例假设实体窗口可跨日，若不允许则额外按 session 对齐。

### 5.4 相似度、分组与状态

- 历史 group mean/std：只用训练集拟合映射，未见组回退全局值。
- 同期横截面 rank/mean：仅当整个截面在预测时同时可见。
- KNN peer features：训练期相关矩阵找相似实体，当前使用已知同伴特征。
- KMeans：可将历史特征相似的实体聚类，不能在盲测数据上拟合。
- 周期去季节性：历史同一时段统计，评估能否改善跨期稳定性。
- 队列/事件变化：不完整的观测只能作为概率证据，不能宣称识别到真实机制。

具体分组、横截面、相似实体和异常样本处理代码见第 10 节独立专题。

## 6. 常用预测模型模块库

### 6.1 根据任务选模型：最少参数记忆

| 模型 | 记忆参数 | 作用 | 备注 |
|---|---|---|---|
| Dummy | strategy | 常数基线 | 必做 |
| LinearRegression | 无 | OLS、系数解释 | 共线性敏感 |
| Ridge | alpha | L2 正则 | 高维相关特征 |
| Lasso | alpha | L1、稀疏 | 需缩放 |
| ElasticNet | alpha, l1_ratio | L1 + L2 | 稀疏又相关 |
| HuberRegressor | epsilon, alpha | 稳健线性 | 极端残差 |
| RandomForest | n_estimators, min_samples_leaf | Bagging | 非线性稳健基线 |
| ExtraTrees | n_estimators, min_samples_leaf | 随机化树 | 高方差特征 |
| GradientBoosting | n_estimators, learning_rate, max_depth | 经典 boosting | 小中型数据 |
| HistGradientBoosting | max_iter, max_leaf_nodes, min_samples_leaf | 高效树 | 内置 sklearn |
| LightGBM | n_estimators, learning_rate, num_leaves | 高效 GBDT | 可选包 |
| XGBoost | n_estimators, learning_rate, max_depth | 正则化 GBDT | 可选包 |
| CatBoost | iterations, depth, learning_rate | 类别友好 boosting | 可选包 |
| KNN | n_neighbors | 局部相似性 | 先标准化，高维可能差 |
| SVR/SVC | C, gamma | 非线性核 | 样本大时昂贵 |
| MLP | hidden_layer_sizes, alpha | 非线性神经网络 | 先缩放 |
| Logistic | C | 分类线性基线 | C 越小正则越强 |
| Naive Bayes | alpha / var_smoothing | 概率分类基线 | 条件独立假设 |
| ARIMA | p,d,q | 单序列统计预测 | 规则时间间隔 |
| Holt-Winters | trend, seasonal_periods | 趋势与周期 | 单序列 |
| Quantile | quantile | 条件分位数、不确定性 | 不是均值预测 |

### 6.2 回归模型工厂（统一 Pipeline）

运行第 2、4 节定义后即可调用。每个条目独立可运行，先选三四个对照，不建议默认训练全部模型。第三方包只在选择对应模型且已安装时导入。

```python
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.linear_model import (LinearRegression, Ridge, Lasso, ElasticNet,
                                  HuberRegressor, LogisticRegression, SGDRegressor)
from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor,
                              GradientBoostingRegressor, HistGradientBoostingRegressor,
                              RandomForestClassifier, ExtraTreesClassifier,
                              GradientBoostingClassifier, HistGradientBoostingClassifier)
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.svm import SVR, SVC
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.compose import TransformedTargetRegressor

def regression_models(nums, cats, include_optional=False):
    raw = {
        "median": (DummyRegressor(strategy="median"), False),
        "mean": (DummyRegressor(strategy="mean"), False),
        "zero": (DummyRegressor(strategy="constant", constant=0), False),
        "ols": (LinearRegression(), True),
        "ridge": (Ridge(alpha=10), True),
        "lasso": (Lasso(alpha=0.01, max_iter=5000), True),
        "elastic": (ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=5000), True),
        "huber": (HuberRegressor(max_iter=1000), True),
        "sgd": (SGDRegressor(loss="huber", alpha=0.001, random_state=SEED), True),
        "tree": (DecisionTreeRegressor(max_depth=4, min_samples_leaf=20, random_state=SEED), False),
        "rf": (RandomForestRegressor(n_estimators=150, min_samples_leaf=5,
                                      n_jobs=-1, random_state=SEED), False),
        "extra": (ExtraTreesRegressor(n_estimators=150, min_samples_leaf=5,
                                      n_jobs=-1, random_state=SEED), False),
        "gb": (GradientBoostingRegressor(n_estimators=200, learning_rate=0.05,
                                         max_depth=3, random_state=SEED), False),
        "gb_huber": (GradientBoostingRegressor(loss="huber", n_estimators=200,
                                               max_depth=3, random_state=SEED), False),
        "hgb": (HistGradientBoostingRegressor(max_iter=200, max_leaf_nodes=31,
                                               learning_rate=0.05, min_samples_leaf=30,
                                               early_stopping=False, random_state=SEED), False),
        "knn": (KNeighborsRegressor(n_neighbors=10, weights="distance"), True),
        "svr": (SVR(C=1, epsilon=0.1, gamma="scale"), True),
        "mlp": (MLPRegressor(hidden_layer_sizes=(64,32), alpha=0.01, max_iter=300,
                             early_stopping=False, random_state=SEED), True)
    }
    if include_optional:
        try:
            from lightgbm import LGBMRegressor
            raw["lgbm"] = (LGBMRegressor(n_estimators=300, learning_rate=0.05,
                            num_leaves=31, min_child_samples=30,
                            reg_lambda=1, verbosity=-1, random_state=SEED), False)
        except ImportError:
            print("LightGBM not installed")
        try:
            from xgboost import XGBRegressor
            raw["xgb"] = (XGBRegressor(n_estimators=300, learning_rate=0.05,
                           max_depth=4, subsample=0.8, colsample_bytree=0.8,
                           objective="reg:squarederror", tree_method="hist",
                           random_state=SEED, n_jobs=4), False)
        except ImportError:
            print("XGBoost not installed")
        try:
            from catboost import CatBoostRegressor
            raw["cat"] = (CatBoostRegressor(iterations=300, depth=5, learning_rate=0.05,
                            verbose=False, random_seed=SEED, allow_writing_files=False), False)
        except ImportError:
            print("CatBoost not installed")
    return {name: Pipeline([("prep", make_preprocessor(nums, cats, scale)),
                            ("model", est)]) for name, (est, scale) in raw.items()}

# models = regression_models(NUM, CAT, include_optional=True)
# model = models["ridge"].fit(dev[FEATURES], dev[TARGET])
# prediction = model.predict(final[FEATURES])  # 仅冻结后评估
# 非负目标拟合 log1p，输出恢复原量纲：
# model = TransformedTargetRegressor(regressor=models["ridge"], func=np.log1p,
#                                    inverse_func=np.expm1)
```

不要给不同目标量纲无脑套固定 alpha 或 SVR epsilon。Lasso、ElasticNet 与 SVR 尤其需要根据尺度和 CV 判断。原生 CatBoost 类别处理可以直接使用原始类别字符串并传 cat_features；本通用工厂为了公平比较和减少记忆，采用共同 OneHot。密集 OneHot 内存过大时不要运行全模型工厂候选。

### 6.3 分类模型工厂（二分类和多分类）

```python
def classification_models(nums, cats, include_optional=False):
    raw = {
        "prior": (DummyClassifier(strategy="prior"), False),
        "logistic": (LogisticRegression(C=1, max_iter=1000, random_state=SEED), True),
        "tree": (DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, random_state=SEED), False),
        "rf": (RandomForestClassifier(n_estimators=150, min_samples_leaf=5,
                                        n_jobs=-1, random_state=SEED), False),
        "extra": (ExtraTreesClassifier(n_estimators=150, min_samples_leaf=5,
                                        n_jobs=-1, random_state=SEED), False),
        "gb": (GradientBoostingClassifier(n_estimators=150, learning_rate=0.05,
                                           max_depth=3, random_state=SEED), False),
        "hgb": (HistGradientBoostingClassifier(max_iter=200, max_leaf_nodes=31,
                                                 min_samples_leaf=30, early_stopping=False,
                                                 random_state=SEED), False),
        "knn": (KNeighborsClassifier(n_neighbors=10, weights="distance"), True),
        "svc": (SVC(C=1, gamma="scale", probability=True, random_state=SEED), True),
        "nb": (GaussianNB(), False),
        "mlp": (MLPClassifier(hidden_layer_sizes=(64,32), alpha=0.01, max_iter=300,
                               early_stopping=False, random_state=SEED), True)
    }
    if include_optional:
        try:
            from lightgbm import LGBMClassifier
            raw["lgbm"] = (LGBMClassifier(n_estimators=300, learning_rate=0.05,
                            num_leaves=31, verbosity=-1, random_state=SEED), False)
        except ImportError:
            print("LightGBM not installed")
        try:
            from xgboost import XGBClassifier
            raw["xgb"] = (XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                            tree_method="hist", random_state=SEED, n_jobs=4), False)
        except ImportError:
            print("XGBoost not installed")
        try:
            from catboost import CatBoostClassifier
            raw["cat"] = (CatBoostClassifier(iterations=300, depth=5, learning_rate=0.05,
                            verbose=False, random_seed=SEED, allow_writing_files=False), False)
        except ImportError:
            print("CatBoost not installed")
    return {name: Pipeline([("prep", make_preprocessor(nums, cats, scale)),
                            ("model", est)]) for name, (est, scale) in raw.items()}
```

分类要先明确标签：二分类通常编码为 0/1，多分类为 0..K-1；外部标签不能进入特征。对于类别不平衡，可以在支持的模型中比较 class_weight="balanced" 与默认设置。训练重加权之后要重新检验概率是否校准。SVC 自带概率估计使用内部划分，不适合直接用于严格时间概率校准；如需时序概率，改用 decision_function 和后续独立时间块校准。大样本优先 Logistic、HGB、GBDT 而非核模型。

### 6.4 时间序列统计模型与季节基线

仅适用于按真实时间排序并在预测频率下规则采样的单变量序列；代码中的 series_train、series_valid 是不相交的连续时间段，valid 不能参与拟合。多步预测不能偷看未来真实值。

```python
def persistence_forecast(series_train, steps):
    return np.repeat(np.asarray(series_train)[-1], steps)

def seasonal_naive(series_train, steps, period):
    x = np.asarray(series_train)
    assert period > 0 and len(x) >= period
    return np.resize(x[-period:], steps)

# 可选 statsmodels
def arima_forecast(series_train, steps, order=(1,1,1)):
    from statsmodels.tsa.arima.model import ARIMA
    return np.asarray(ARIMA(series_train, order=order).fit().forecast(steps))

def holt_forecast(series_train, steps, period=None):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    kwargs = {"trend": "add"}
    if period is not None:
        kwargs.update(seasonal="add", seasonal_periods=period)
    return np.asarray(ExponentialSmoothing(series_train, **kwargs).fit().forecast(steps))

# p = seasonal_naive(series_train, len(series_valid), period=24)
# ARIMA 的 d=0/1、p/q=0..2 可从少量候选开始；季节 ARIMA 用 SARIMAX。
```

区分滚动一步预测（前一真实标签已发布后更新）和固定起点多步预测（未来标签未知，需要递归或直接多步模型）。在面板数据中 Lag + GBDT 常是更快的通用方案。

### 6.5 分位数、不确定性与预测区间

```python
def quantile_models(nums, cats, quantiles=(0.1, 0.5, 0.9)):
    # sklearn 经典 GB 的 quantile loss，适合中等规模数据
    return {q: Pipeline([
        ("prep", make_preprocessor(nums, cats)),
        ("model", GradientBoostingRegressor(loss="quantile", alpha=q,
                   n_estimators=150, max_depth=3, random_state=SEED))
    ]) for q in quantiles}

# qs = quantile_models(NUM, CAT)
# preds = {q: m.fit(X_train, y_train).predict(X_valid) for q,m in qs.items()}
# lo, hi = np.minimum(preds[0.1], preds[0.9]), np.maximum(preds[0.1], preds[0.9])
# coverage = np.mean((y_valid >= lo) & (y_valid <= hi))
# width = np.mean(hi-lo)
```

分位数预测需要 pinball loss 与覆盖率验证。单独拟合的分位数可能交叉，简单排序只是处理输出，不能保证校准。也可使用独立校准集的 conformal prediction；时间依赖和分布漂移会破坏普通交换性假设下的覆盖保证。

### 6.6 无监督模型：聚类、异常识别

它们通常生成新的解释性变量或风险标记，而不是独立替代有监督预测。只能使用训练集 fit。

```python
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest

def unsupervised_features(train, other, cols):
    a,b=train.copy(),other.copy()
    prep=make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    X,Z=prep.fit_transform(a[cols]),prep.transform(b[cols])
    km=KMeans(n_clusters=min(5,len(a)),n_init=10,random_state=SEED).fit(X)
    iso=IsolationForest(n_estimators=100,random_state=SEED).fit(X)
    for frame,mat in [(a,X),(b,Z)]:
        frame["cluster"]=km.predict(mat)
        frame["anomaly_score"]=-iso.score_samples(mat)
        frame["cluster_distance"]=km.transform(mat).min(axis=1)
    return a,b

# 每折调用一次；cluster 作为无序类别时考虑 OneHot。
# anomaly_score 高仅代表异常程度，不证明该数据是错误。
```

### 6.7 序列神经网络（可选 PyTorch）：GRU / LSTM

只有当时间序列上下文确实有价值、数据量足够、并且计算环境允许时尝试。若时间短优先 Lag + Ridge/GBDT。以下模块输入已由训练期预处理并标准化的三维数组 X（N, lookback, features），目标 y 为对应窗口最后时点的未来标签。窗必须在实体内、按真实时间向后构造；不能跨越不允许的 session 或实体边界。

```python
def make_sequence_arrays(features, target, lookback=16):
    # 单个已排序、无缺失的连续实体序列；多个实体请分别调用再拼接
    a,b=np.asarray(features),np.asarray(target)
    assert len(a)==len(b) and len(a)>=lookback
    X=np.stack([a[i-lookback+1:i+1] for i in range(lookback-1,len(a))])
    return X,b[lookback-1:]

def train_sequence(X_train,y_train,X_valid,kind="gru",classification=False,
                   epochs=10,hidden=32):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    torch.manual_seed(SEED)
    assert kind in ("gru","lstm")
    class SeqModel(nn.Module):
        def __init__(self,n_features):
            super().__init__()
            rnn=nn.GRU if kind=="gru" else nn.LSTM
            self.rnn=rnn(n_features,hidden,batch_first=True)
            self.head=nn.Linear(hidden,1)
        def forward(self,x):
            z,_=self.rnn(x)
            return self.head(z[:,-1,:]).squeeze(-1)
    model=SeqModel(X_train.shape[-1])
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-3)
    loss_fn=nn.BCEWithLogitsLoss() if classification else nn.MSELoss()
    loader=DataLoader(TensorDataset(torch.tensor(X_train,dtype=torch.float32),
                                  torch.tensor(y_train,dtype=torch.float32)),
                      batch_size=256,shuffle=True)
    model.train()
    for _ in range(epochs):
        for x,y in loader:
            optimizer.zero_grad()
            loss=loss_fn(model(x),y)
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        p=model(torch.tensor(X_valid,dtype=torch.float32))
        if classification:
            p=torch.sigmoid(p)
    return model,p.cpu().numpy()
```

序列构造不等于时序验证：仍须使用窗口末端的预测时点和标签结束时间划分，所有窗口覆盖的预测上下文合法才可以训练。训练、验证之间共享过去已知输入通常合法，但不能共享未来标签。上例没有自动 early stopping、多分类或设备加速；这是最小可选模块而非推荐默认模型。

## 7. 统一指标、模型比较与调参

### 7.1 指标函数：统一为损失（越小越好）

| 指标 | 主要意义 |
|---|---|
| MAE | 绝对误差，对大残差较稳健 |
| RMSE | 强调大误差 |
| RMSPE | 相对误差；目标为零需单独规则 |
| RMSLE | 非负目标的 log1p 空间误差 |
| R² | 相对目标均值基线的拟合效果 |
| R² vs zero | 相对零预测的平方误差改善，不是标准 R² |
| Pearson/Spearman | 线性/排序能力 |
| Accuracy | 整体正确率 |
| Balanced Accuracy | 各类别召回的等权平均 |
| AUC | 排序能力 |
| LogLoss / Brier | 概率质量 |
| 加权指标 | 符合指定样本重要性；不得改评价权重 |

```python
def loss_value(y, pred, metric="mae", w=None):
    y, p = np.asarray(y), np.asarray(pred)
    if w is not None:
        w = np.asarray(w, dtype=float)
        assert len(w)==len(y) and np.isfinite(w).all() and (w>=0).all() and w.sum()>0
    avg = lambda a: np.average(a, weights=w)
    if metric == "mae": return mean_absolute_error(y,p,sample_weight=w)
    if metric == "rmse": return np.sqrt(mean_squared_error(y,p,sample_weight=w))
    if metric == "rmspe":
        if np.any(y==0): raise ValueError("define zero-target policy first")
        return np.sqrt(avg(((y-p)/y)**2))
    if metric == "rmsle":
        if np.any(y<0) or np.any(p<0): raise ValueError("RMSLE requires nonnegative values")
        return np.sqrt(avg((np.log1p(y)-np.log1p(p))**2))
    if metric == "r2": return -r2_score(y,p,sample_weight=w)
    if metric == "r2_zero":
        denom = avg(y*y)
        if denom <= 0: return np.nan
        return -(1-avg((y-p)**2)/denom)
    if metric == "accuracy": return -accuracy_score(y,p,sample_weight=w)
    if metric == "balanced_accuracy": return -balanced_accuracy_score(y,p,sample_weight=w)
    if metric == "f1": return -f1_score(y,p,average="weighted",sample_weight=w)
    if metric == "auc":
        return -roc_auc_score(y,p,sample_weight=w) if p.ndim==1 else -roc_auc_score(
            y,p,sample_weight=w,multi_class="ovr",average="weighted")
    if metric == "logloss":
        return log_loss(y,p,sample_weight=w,labels=np.arange(p.shape[1]))
    if metric == "brier": return brier_score_loss(y,p,sample_weight=w)
    raise ValueError(metric)

def predict_for_metric(model, X, metric):
    if metric in ("auc", "logloss", "brier"):
        p = model.predict_proba(X)
        assert np.array_equal(model.classes_, np.arange(p.shape[1])), "encode labels 0..K-1"
        if metric == "brier" and p.shape[1] != 2:
            raise ValueError("this template uses binary Brier only")
        return p[:,1] if metric in ("auc","brier") and p.shape[1]==2 else p
    return model.predict(X)
```

对所有模型的 CV 使用一致主指标。R²、AUC 等在函数内取负，是为了让排序统一为越小越好；报告时恢复为正向的原指标。RMSPE 若目标非零，使用 1/y² 训练权重可使 MSE 对应相对平方误差；极端权重需审计，不能擅改评分权重。

### 7.2 统一 CV 与 OOF 预测

```python
def compare_models(models, data, features, target, folds, metric="mae",
                   eval_weight=None, train_weight=None):
    rows, oof = [], {}
    for name, proto in models.items():
        for k, (tr, va) in enumerate(folds):
            t0 = time.perf_counter()
            model = clone(proto)
            a, b = data.iloc[tr], data.iloc[va]
            kwargs = {}
            if train_weight is not None:
                # 只用于确认 fit 支持 sample_weight 的模型
                kwargs["model__sample_weight"] = a[train_weight].to_numpy()
            from sklearn.base import is_classifier
            if is_classifier(model) and set(a[target]) != set(data[target]):
                raise ValueError("classification fold lacks a class")
            model.fit(a[features], a[target], **kwargs)
            pred = np.asarray(predict_for_metric(model, b[features], metric))
            ptr = predict_for_metric(model, a[features], metric)
            if name not in oof:
                oof[name] = np.full((len(data),)+pred.shape[1:], np.nan)
            if np.isfinite(oof[name][va]).any():
                raise ValueError("validation rows repeat; use separate OOF storage")
            oof[name][va] = pred
            rows.append({"model": name, "fold": k, "n": len(b),
                         "train_loss": loss_value(a[target], ptr, metric,
                                                   None if eval_weight is None else a[eval_weight]),
                         "valid_loss": loss_value(b[target], pred, metric,
                                                   None if eval_weight is None else b[eval_weight]),
                         "seconds": time.perf_counter()-t0})
    detail = pd.DataFrame(rows)
    summary = detail.groupby("model").agg(
        train=("train_loss","mean"), mean=("valid_loss","mean"),
        std=("valid_loss","std"), worst=("valid_loss","max"),
        folds=("valid_loss","count"), seconds=("seconds","sum"))
    summary["gap"] = summary["mean"] - summary["train"]
    return detail, summary.sort_values("mean"), oof

# === 最少操作示例：已运行第 3、4 节建立 dev, final, folds, FEATURES, NUM, CAT ===
# models = regression_models(NUM, CAT, include_optional=True)
# candidates = {n:models[n] for n in ["median","ridge","hgb"]}
# classification 时使用 classification_models，候选 prior/logistic/hgb
# detail, summary, oof = compare_models(candidates, dev, FEATURES, TARGET, folds, METRIC)
# print(summary)
# print(detail.pivot(index="fold", columns="model", values="valid_loss"))
# winner_name = summary.index[0]  # 还需结合最差折、复杂度、差值大小判断
# winner = clone(candidates[winner_name]).fit(dev[FEATURES], dev[TARGET])
# pred = predict_for_metric(winner, final[FEATURES], METRIC)
# print("final loss:", loss_value(final[TARGET], pred, METRIC))
```

时间折中最早一段没有 OOF 预测，需用有效掩码；OOF 预测可用于开发期对比，不代表独立最终盲测。交叉验证折均值与所有 OOF 样本合并的指标并不总是相同，特别是 R²、RMSE、组权重指标。

### 7.3 少量参数网格，不记复杂配置

```python
def parameter_grid(name):
    grids = {
        "ridge": {"model__alpha": [0.1,1,10,100]},
        "lasso": {"model__alpha": [0.001,0.01,0.1]},
        "elastic": {"model__alpha": [0.001,0.01,0.1], "model__l1_ratio":[0.2,0.8]},
        "logistic": {"model__C": [0.1,1,10]},
        "rf": {"model__min_samples_leaf":[3,10], "model__max_depth":[8,None]},
        "extra": {"model__min_samples_leaf":[3,10]},
        "hgb": {"model__max_leaf_nodes":[15,31], "model__min_samples_leaf":[20,80]},
        "gb": {"model__max_depth":[2,3], "model__n_estimators":[100,250]},
        "lgbm": {"model__num_leaves":[15,31], "model__min_child_samples":[30,100]},
        "xgb": {"model__max_depth":[3,5], "model__learning_rate":[0.03,0.1]},
        "cat": {"model__depth":[4,6]},
        "knn": {"model__n_neighbors":[5,15,30]},
        "svr": {"model__C":[0.1,1,10], "model__gamma":["scale"]},
        "mlp": {"model__hidden_layer_sizes":[(32,), (64,32)], "model__alpha":[0.001,0.01]}
    }
    return grids[name]

def tune(model, grid, data, features, target, folds, metric):
    def scorer(est, X, y):
        return -loss_value(y, predict_for_metric(est,X,metric), metric)
    search = GridSearchCV(model, grid, cv=folds, scoring=scorer,
                          n_jobs=1, refit=True, return_train_score=True, error_score="raise")
    search.fit(data[features], data[target])
    return search

# search = tune(models["ridge"], parameter_grid("ridge"), dev, FEATURES, TARGET, folds, METRIC)
# print(search.best_params_, -search.best_score_)
# candidate = search.best_estimator_  # 已在 dev 全部数据 refit
```

此调参函数默认不加权；若题目加权，使用上节 compare_models 手工遍历 ParameterGrid 并传正确训练/评价权重，不能直接将普通 GridSearchCV 分数解释成指定加权结果。

Early stopping：需要开发集内部的额外验证段。原始 X 不能直接作为 Pipeline 最终模型的 eval_set（预处理可能尚未应用），应先 fit 预处理器，再 transform 训练及 early-stopping 数据；外部盲测不能参加轮数选择。快速模式固定 n_estimators/max_iter 并比较少量值，最容易保证跨版本可复用。

### 7.4 什么时候选哪个模型？

- Ridge 与树相当：可能线性结构占主导，也可能复杂模型欠拟合，分析残差再判断。
- 单折高分但平均分、最差折差：不急于选择；检查过拟合、状态漂移。
- 大量训练分改善而验证不变：减少树深/叶数，增大叶最小样本、正则，缩小超参搜索。
- 各折均小幅改善：配对比较损失、误差差值区间及计算时间。
- 两模型表现接近：查看残差相关，考虑简单融合而不是过度叠加。

### 7.5 最小端到端执行入口（复制后只改配置）

先执行第 2–7 节的函数定义。下面是独立静态回归例子，用真实数据时只需修改配置；时序/分组任务修改 MODE、TIME_COL、GROUP_COL、END，不要仅依赖默认 IID 切分。若有外部未标注测试文件，final 是内部留出的评估集，test 是额外推理集。

```python
# 将整个区块取消注释后执行；仅用真实数据本身。
# df = pd.read_csv("train.csv").reset_index(drop=True)
# TARGET, MODE = "target", "iid"
# TIME_COL, GROUP_COL, END = None, None, None
# TASK, METRIC = "regression", "mae"
# EXCLUDE = [TARGET, TIME_COL, GROUP_COL, END, "id", "weight"]
# df = df.dropna(subset=[TARGET])
# dev, final = holdout_split(df, MODE, TARGET, TIME_COL, GROUP_COL,
#                            TASK=="classification", label_end=END)
# FEATURES = [c for c in dev if c not in EXCLUDE and dev[c].notna().any()]
# NUM, CAT = prepare_columns(dev, FEATURES)
# dev, final = clean_schema(dev,NUM,CAT),clean_schema(final,NUM,CAT)
# folds = list(make_folds(dev, MODE, TARGET, TIME_COL, GROUP_COL,
#                         TASK=="classification", label_end=END))
# bank = regression_models(NUM,CAT) if TASK=="regression" else classification_models(NUM,CAT)
# names = ["median","ridge","hgb"] if TASK=="regression" else ["prior","logistic","hgb"]
# detail,summary,oof = compare_models({n:bank[n] for n in names},
#                                    dev,FEATURES,TARGET,folds,METRIC)
# print(summary)
# # 使用 summary、fold consistency 等冻结候选。此处仅示例选择 mean loss 最小者。
# best = summary.index[0]
# winner = clone(bank[best]).fit(dev[FEATURES],dev[TARGET])
# pred = predict_for_metric(winner,final[FEATURES],METRIC)
# print("Final loss:", loss_value(final[TARGET],pred,METRIC))
# # external test inference:
# # test = clean_schema(pd.read_csv("test.csv"),NUM,CAT)
# # prediction = winner.predict(test[FEATURES])
```

若分类标签不是整数 0..K-1，先按题意固定类别映射并保存；若要加新特征，先确认信息可用性，再于开发集内比较。最后评估只执行一次，避免把 final 变成新的调参集。

## 8. 进阶研究：从预测分数到证据

### 8.1 特征组消融与负对照

一次改变一组信息，固定模型、数据切分、评价指标；不要把更新特征、增样本、调参三种影响混在一起。

```python
def ablation(data, target, folds, feature_sets, metric="mae", category_cols=None):
    records = []
    for name, cols in feature_sets.items():
        nums, cats = prepare_columns(data, cols, None if category_cols is None else
                                     [c for c in cols if c in category_cols])
        model = regression_models(nums, cats)["hgb"]
        # 输入需已按第 4 节 clean_schema，分类时换 classification_models
        detail, _, _ = compare_models({name: model}, data, cols, target, folds, metric)
        records.append(detail)
    out = pd.concat(records, ignore_index=True)
    table = out.pivot(index="fold", columns="model", values="valid_loss")
    return table, table.agg(["mean","std","max"])

# feature_sets = {"raw": raw_cols, "raw+history": raw_cols+hist_cols,
#                 "raw+history+cross": raw_cols+hist_cols+cross_cols}
# table, summary = ablation(dev, TARGET, folds, feature_sets)
```

控制变量设计：

| 模型 | 特征 | 结论 |
|---|---|---|
| M0 | Basic | 基准 |
| M1 | Basic + New | 新特征有无边际作用 |
| M2 | Basic + Proxy | 普通解释能否替代 |
| M3 | Basic + Proxy + New | 控制代理以后是否仍有增量 |

例如面积总和由原始各项面积决定，本身不是新增原始信息，但可简化模型表示。对于代数恒等关系 X=A+B，同时放入所有三列会产生完全共线性；不要宣称三个独立机制。类似地，对静态特征做严格单调变换不会改变排序；动态标准化则可能改变不同时间点之间的排名。

### 8.2 Pooled vs Group / Rolling correlation

```python
def group_ic(data, x, y, group, method="spearman", min_n=20):
    rows = []
    for k, g in data.groupby(group):
        pair = g[[x,y]].dropna()
        if len(pair)>=min_n and pair[x].nunique()>1 and pair[y].nunique()>1:
            rows.append({"group": k, "n":len(pair), "ic":pair[x].corr(pair[y],method=method)})
    out = pd.DataFrame(rows, columns=["group","n","ic"])
    sd = out.ic.std()
    return out, {"pooled":data[x].corr(data[y],method=method),
                 "mean_group_ic":out.ic.mean(), "std":sd,
                 "icir":out.ic.mean()/sd if sd>0 else np.nan,
                 "positive_ratio":(out.ic>0).mean()}

# ic, stats = group_ic(dev,"feature","target","date")
# ic.set_index("group").ic.rolling(10).mean().plot()
```

整体相关性可能由组间均值差异驱动，组内相关性却很弱（Simpson's paradox）。每组相关性要同时报告样本量，ICIR 不等同于显著性 t 值。

### 8.3 统计回归：OLS、VIF、控制变量

```python
# 可选依赖 statsmodels；使用明确已清理的少量数值变量
def ols_report(data, cols, target, hac_lags=None):
    import statsmodels.api as sm
    sample = data[cols+[target]].dropna()
    X = sm.add_constant(sample[cols], has_constant="add")
    model = sm.OLS(sample[target], X)
    if hac_lags is None:
        fit = model.fit(cov_type="HC3")  # 异方差稳健，不处理时间相关
    else:
        # 调用前必须按真实时间排序；单序列且 lag 选择有依据
        fit = model.fit(cov_type="HAC", cov_kwds={"maxlags":hac_lags})
    return fit

def vif_table(data, cols):
    import statsmodels.api as sm
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    X = sm.add_constant(data[cols].dropna(), has_constant="add")
    return pd.Series([variance_inflation_factor(X.values, i)
                      for i in range(1,X.shape[1])], index=cols)

# print(ols_report(dev, ["x1","x2"], TARGET).summary())
```

系数显著不意味着样本外有效，更不意味着因果关系。HAC 单序列公式不应机械应用于交错面板；面板可考虑按实体或时间的聚类标准误。对同一日期/实体大量相关记录，普通行级样本量会夸大有效独立样本数。

### 8.4 配对损失、Bootstrap 与不确定性

比较相同评估行的损失差。正的 improvement 表示候选损失低于基准；区间包含零时不宜宣称可靠提升。

```python
def paired_block_ci(y, p_base, p_new, block=10, n_boot=1000,
                    metric="mae", seed=42):
    # 输入为按真实时间排序且规则/可比较间隔的 1D 观测。
    # 面板先把行级配对损失按日期或事件聚合，再直接 bootstrap 差值。
    y,p0,p1 = map(np.asarray,(y,p_base,p_new))
    if metric=="mae":
        diff = np.abs(y-p0)-np.abs(y-p1)
    elif metric=="mse":
        diff = (y-p0)**2-(y-p1)**2
    else:
        raise ValueError("use mae or mse; nonadditive metric needs direct resampled scoring")
    return block_ci(diff, block, n_boot, seed)

def block_ci(diff, block=10, n_boot=1000, seed=42):
    diff = np.asarray(diff, dtype=float)
    n = len(diff)
    assert n>1 and 1<=block<=n and np.isfinite(diff).all()
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        start = rng.integers(0,n,size=int(np.ceil(n/block)))
        idx = ((start[:,None]+np.arange(block))%n).ravel()[:n]
        vals.append(diff[idx].mean())
    return {"improvement":diff.mean(), "lo":np.quantile(vals,0.025),
            "hi":np.quantile(vals,0.975)}

# panel: 每个日期等权（不同于 pooled 行等权）
# e = pd.DataFrame({"date": date, "diff": abs(y-p_base)-abs(y-p_new)})
# print(block_ci(e.groupby("date")["diff"].mean().sort_index().values))
```

区块长度应覆盖主要依赖尺度，并做敏感性分析。Bootstrap 不会自动解决之前反复调参的选择偏差；不应把重复探索的时间区间称为独立确认。

### 8.5 数据漂移与 KS / PSI

```python
from scipy.stats import ks_2samp, wasserstein_distance

def drift_table(train, valid, cols):
    rows = []
    for c in cols:
        a, b = train[c].dropna(), valid[c].dropna()
        if not len(a) or not len(b):
            continue
        ks = ks_2samp(a,b)
        rows.append({"feature":c,"ks":ks.statistic,"ks_p":ks.pvalue,
                     "wasserstein":wasserstein_distance(a,b),
                     "missing_train":train[c].isna().mean(),
                     "missing_valid":valid[c].isna().mean()})
    return pd.DataFrame(rows).sort_values("ks",ascending=False) if rows else pd.DataFrame()

def psi(train_col, valid_col, bins=10, eps=1e-6):
    a,b = train_col.dropna(),valid_col.dropna()
    if a.nunique()<2 or len(b)==0:
        return np.nan
    edges=np.unique(np.quantile(a,np.linspace(0,1,bins+1)))
    edges[0],edges[-1]=-np.inf,np.inf
    p=np.histogram(a,bins=edges)[0]/len(a)
    q=np.histogram(b,bins=edges)[0]/len(b)
    p,q=np.maximum(p,eps),np.maximum(q,eps)
    return np.sum((q-p)*np.log(q/p))
```

KS 检验 p 值在依赖样本中不可直接按独立观测解释；大样本微小差异也会显著。Wasserstein 有量纲，跨变量比较需尺度化。PSI 要固定训练分箱，同时报告缺失率。Adversarial Validation 的完整代码见第 10.6 节；识别 P(X) 变化不等于识别 P(Y|X) 变化。

### 8.6 分类概率校准与阈值选择

必须在独立的校准集或前向 OOF 上 fit，之后在未参与权重/阈值选择的验证块评价。

```python
from sklearn.calibration import calibration_curve

def fit_platt(y_cal, p_cal):
    p=np.clip(np.asarray(p_cal),1e-6,1-1e-6)
    logit=np.log(p/(1-p)).reshape(-1,1)
    return LogisticRegression(C=1).fit(logit,y_cal)

def platt_predict(calibrator,p):
    p=np.clip(np.asarray(p),1e-6,1-1e-6)
    return calibrator.predict_proba(np.log(p/(1-p)).reshape(-1,1))[:,1]

def choose_threshold(y,p,metric="f1"):
    # y,p 必须来自开发校准集，不能在最终测试集选择
    scores=[(t,loss_value(y,(p>=t).astype(int),metric))
            for t in np.linspace(0.1,0.9,17)]
    return min(scores,key=lambda x:x[1])[0]

def plot_calibration(y,p):
    actual,pred=calibration_curve(y,p,n_bins=10,strategy="quantile")
    plt.plot(pred,actual,"o-")
    plt.plot([0,1],[0,1],"--")
    plt.xlabel("Predicted probability"); plt.ylabel("Observed frequency")
    plt.show()
```

Temperature Scaling 作用于 logit（除以正温度），在二分类 0.5 阈值下不改变硬标签；可能改善 LogLoss 但 Accuracy 不变。Platt 可以改变边界，可能同时改善或损害准确率。题目若指定 0.5/固定阈值，则不要用调阈值替代规定。

### 8.7 集成与 OOF stacking

```python
def best_blend(y_cal,p1,p2,metric="mae"):
    # 这里适用于回归或概率指标；分类硬标签要先融合概率再阈值
    return min(np.linspace(0,1,11),
               key=lambda w: loss_value(y_cal,w*p1+(1-w)*p2,metric))

# OOF 字典来自 compare_models；时序 OOF 最早一段没有预测
# a,b = oof["ridge"],oof["hgb"]
# mask = np.isfinite(a)&np.isfinite(b)
# print(np.corrcoef(dev[TARGET].values[mask]-a[mask],
#                   dev[TARGET].values[mask]-b[mask]))
# 在开发集内部更早 OOF 选择权重，后续 OOF 或独立校准后验证块评估。
# 固定权重后，在完整开发集重训两个基模型，最终只验证一次。
```

Stacking 的二阶段模型只能使用基模型未拟合过对应样本的 OOF 预测。开放式项目中优先简单均权或少量固定权重；如果更复杂的门控模型没有稳定增量，不应选择它。

## 9. 结果展示与交付

### 9.1 特征重要性：三种视角

```python
from sklearn.inspection import permutation_importance

def importance_table(fitted, X_eval, y_eval, metric="mae"):
    # X_eval 是独立开发验证数据；避免用盲测结果调模型
    def scorer(est,X,y):
        return -loss_value(y,predict_for_metric(est,X,metric),metric)
    result=permutation_importance(fitted,X_eval,y_eval,scoring=scorer,
                                  n_repeats=5,random_state=SEED,n_jobs=1)
    return pd.DataFrame({"feature":X_eval.columns,"importance":result.importances_mean,
                         "std":result.importances_std}).sort_values("importance",ascending=False)

def model_native_importance(fitted):
    prep=fitted.named_steps["prep"]
    estimator=fitted.named_steps["model"]
    names=prep.get_feature_names_out() # 旧版本缺此方法时用 permutation importance
    if hasattr(estimator,"feature_importances_"):
        values=estimator.feature_importances_
    elif hasattr(estimator,"coef_"):
        coef=np.asarray(estimator.coef_)
        values=coef if coef.ndim==1 else np.abs(coef).mean(axis=0)
    else:
        raise ValueError("this model has no native importance")
    return pd.Series(values,index=names).sort_values(key=abs,ascending=False)

# imp=importance_table(model,X_val,y_val)
# imp.head(15).sort_values("importance").plot.barh(x="feature",y="importance",legend=False)
# plt.tight_layout(); plt.show()
```

模型原生 gain/split/impurity importance 的含义不同；线性系数依赖尺度和共线性；Permutation importance 反映当前模型在当前评估集上的边际依赖，不等于因果效应。强相关变量可能互相替代，可改用特征组联合打乱或消融。对于时间/面板数据，随机行 permutation 可能制造不合理的输入组合，应考虑组内或区块置换。

可选：在已安装 SHAP 时用 TreeExplainer 解释支持的树模型；先拿 Pipeline 的 prep.transform(X)，取少量样本以降低时间成本。树解释需与实际特征维度对应；不要解释编码前后错位的列名。

### 9.2 通用回归诊断图

```python
def regression_diagnostics(y,p):
    y,p=np.asarray(y),np.asarray(p)
    r=y-p
    fig,ax=plt.subplots(2,2,figsize=(10,8))
    ax[0,0].scatter(y,p,s=6,alpha=0.3)
    lo,hi=min(y.min(),p.min()),max(y.max(),p.max())
    ax[0,0].plot([lo,hi],[lo,hi],"--")
    ax[0,0].set(xlabel="Actual",ylabel="Prediction")
    ax[0,1].scatter(p,r,s=6,alpha=0.3)
    ax[0,1].axhline(0,linestyle="--")
    ax[0,1].set(xlabel="Prediction",ylabel="Residual (y-p)")
    ax[1,0].hist(r,bins=40); ax[1,0].set_title("Residual distribution")
    e=pd.DataFrame({"y":y,"p":p})
    e["bucket"]=pd.qcut(e.p,10,duplicates="drop")
    q=e.groupby("bucket",observed=True)[["y","p"]].mean()
    ax[1,1].plot(q.p,q.y,"o-")
    ax[1,1].plot([lo,hi],[lo,hi],"--")
    ax[1,1].set(xlabel="Mean prediction",ylabel="Mean actual")
    plt.tight_layout(); plt.show()

def subgroup_errors(y,p,group):
    e=pd.DataFrame({"y":np.asarray(y),"p":np.asarray(p),"group":np.asarray(group)})
    e["r"]=e.y-e.p; e["ae"]=e.r.abs(); e["se"]=e.r**2
    out=e.groupby("group",dropna=False).agg(n=("r","size"),bias=("r","mean"),
                                             mae=("ae","mean"),mse=("se","mean"))
    out["rmse"]=np.sqrt(out.mse)
    return out.sort_values("mae",ascending=False)
```

对极端目标、类别、缺失状态、分布漂移区间进行分层时，同时报告 n 和相对误差。用真实标签定义的困难组仅用于事后诊断，不能作为实时模型分流条件。

### 9.3 分类诊断图

```python
from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay,
                             classification_report, roc_curve, precision_recall_curve)

def classification_diagnostics(y,p,threshold=0.5):
    # 二分类概率 p
    y,p=np.asarray(y),np.asarray(p)
    hat=(p>=threshold).astype(int)
    print(classification_report(y,hat,zero_division=0))
    print("accuracy",accuracy_score(y,hat),
          "balanced",balanced_accuracy_score(y,hat),
          "auc",roc_auc_score(y,p),"logloss",log_loss(y,p,labels=[0,1]))
    ConfusionMatrixDisplay(confusion_matrix(y,hat,labels=[0,1])).plot()
    plt.show()
    fpr,tpr,_=roc_curve(y,p)
    precision,recall,_=precision_recall_curve(y,p)
    fig,ax=plt.subplots(1,2,figsize=(9,4))
    ax[0].plot(fpr,tpr); ax[0].plot([0,1],[0,1],"--"); ax[0].set_title("ROC")
    ax[1].plot(recall,precision); ax[1].set_title("Precision-Recall")
    plt.tight_layout(); plt.show()
    plot_calibration(y,p)
```

### 9.4 汇报、图表和实验日志

| 图表/表格 | 回答的问题 |
|---|---|
| Schema / data audit | 原始数据是否可靠？ |
| Target distribution + missing bar chart | 是否偏态、重尾或缺失非随机？ |
| Feature vs target / correlation | 哪些关系值得研究？ |
| Baseline + CV model comparison | 复杂模型改善多少？ |
| Feature-group ablation | 新特征是否有增量？ |
| Per-fold score / worst-fold table | 改善跨期是否稳定？ |
| Feature importance | 模型依赖哪些信息？ |
| Actual vs pred / residual plot | 是否存在系统性误差？ |
| Subgroup / hard case analysis | 在哪里失效？ |
| Distribution shift / parameter sensitivity | 泛化有何风险？ |

```python
# 保存开发期研究记录与冻结模型（实际运行时取消注释）
# import json, joblib
# detail.to_csv("cv_detail.csv",index=False)
# summary.to_csv("model_comparison.csv")
# joblib.dump(winner,"model.joblib")
# with open("experiment_config.json","w") as f:
#     json.dump({"features":FEATURES,"metric":METRIC,"seed":SEED,
#                "sklearn":sklearn.__version__},f,indent=2)
# 如果有外部测试集，保留其原始 ID 顺序，模型推理后核对行数及列格式
# submission = pd.DataFrame({"id":test["id"],"target":winner.predict(test[FEATURES])})
# assert len(submission)==len(test) and submission["id"].is_unique
# submission.to_csv("submission.csv",index=False)
```

复现记录还应包含数据版本/哈希、具体切分、实际参数、依赖版本、随机种子和失败实验。不同库或硬件版本可能产生微小数值差异。

### 9.5 英文讨论语料

| 问题 | 可参考的表达 |
|---|---|
| 为什么先审计？ | I would first understand the data-generating process and the prediction-time information set. |
| 为什么这个切分？ | The validation protocol should reflect the intended deployment scenario. |
| 为什么先做简单模型？ | A meaningful baseline helps quantify the incremental value of additional complexity. |
| 为什么做消融？ | I would add feature groups incrementally to isolate their marginal predictive contribution. |
| 为什么不选最高分？ | The best result on a single period may be unstable across folds. |
| 怎样理解高相关？ | The association may be driven by between-group differences or confounding variables. |
| 怎样对比两个特征？ | A new representation is not necessarily a new source of information. |
| 怎样理解大误差？ | I would distinguish genuine extreme events from measurement errors and examine their contribution to loss. |
| 如何处理分布漂移？ | I would evaluate both the magnitude of covariate shift and the stability of conditional relationships. |
| 为什么复杂方案无效？ | Additional complexity may not provide independent information or consistent out-of-sample gains. |
| 改善是否可信？ | I would compare paired errors and account for temporal or group dependence. |
| 如何讨论因果？ | Predictive relevance does not establish causality. |
| 下一步是什么？ | I would prioritize fresh validation, targeted error analysis and testable hypotheses. |

报告结构：Problem → Data → Observations → Method → Validation → Results → Diagnostics → Limitations & Next Steps。每项结论区分 observed fact、hypothesis 与 evidence；不要将假设冒充事实。真实项目的失败结果同样是研究产出。

## 10. 按现象选择实验：11 类诊断与解决代码（面板数据专用）

本模块保留并整合现有两份相同诊断笔记的完整方法。以下独立于第 2–9 节，使用 D、T、S、Y、FEATS 作为字段名常量；建议新开一个 notebook 或独立执行环境，避免变量被前面模块覆盖。股票可替换为任何实体（设备、商品、用户、地区）。先准备 df（仅开发期，保留最终盲测之外），执行 10.0，然后**按需要**执行某一专题。非面板数据无需人工创造不存在的时间或实体。

**统一约束：** 原专题使用 MAE 演示回归；若原题要求其他指标、样本权重或分类，应将模板中的 score、模型及诊断量同步替换。GAP 只是时间块间隔；如标签跨边界，另按真实 label_available_time 在每个训练折过滤。以下涉及分组、相关矩阵、剪裁、缩放的拟合结果，在正式 CV 中必须在每折训练数据重新计算；不得从整个开发区间预先拟合再回测其内部折。若验证集已经用于多个专题或候选选择，不再是盲测。

### 10.0 统一准备：数据、指标、验证与模型

假设每行是一只股票在一个时刻的观测：

- `date_id`：按时间递增的日期；`time_id`：日内时点；`stock_id`：标的 ID；`target`：目标。
- 下文假定已存在 pandas DataFrame `df`，并将实际的字段名替换成下面常量。若仅有时间戳，先提取日期及日内顺序。对于被匿名化或打乱的 time_id，不可直接假定数字大小等于时间先后。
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

def weighted_r2_zero(y, p, w):
    y, p, w = map(np.asarray, (y, p, w))
    denom = np.sum(w*y**2)
    return 1 - np.sum(w*(y-p)**2)/denom if denom > 0 else np.nan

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

### 10.1 不同日期分数差异很大：时间稳健性、滚动窗口

#### 现象与假设

某些日期预测很好，而另一些日期完全失效。可能由于市场 regime 切换、当天目标波动增大、数据缺失、样本数变化或模型老化。不能仅凭 MAE 上升就断言信号消失：当天目标规模也可能增加。

#### 诊断代码：按日期拆分误差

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

#### 解决代码：对比训练窗口与多个时间折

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

### 10.2 不同股票表现差异很大：Local Model、分组特征

#### 现象与假设

不同股票的流动性、价格尺度、波动和微观结构存在差异；也可能仅仅是高波动股票的误差天然更大。需要同时检查样本量、绝对与相对误差。

#### 诊断代码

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

#### 解决 A：训练集分组统计量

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

#### 解决 B：全局与局部模型的收缩融合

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

### 10.3 极端样本贡献大部分损失：异常分析、稳健损失

#### 现象与假设

少量极端残差主导平方损失，可能是标签错误、尺度不一致或真实尾部风险；真实极端事件通常不应删除。

#### 诊断代码：损失集中度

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

#### 解决 A：Robust loss（模型训练目标与评估指标分开）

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

#### 解决 B：特征剪裁与异常标记（阈值只由训练集确定）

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

### 10.4 目标存在显著自相关：Lag、Rolling、Persistence

#### 现象与假设

过去的高波动可能持续到未来；收益率也可能呈现短期反转或自相关。对于重叠标签，自相关可能仅来自共同的未来窗口，不能直接证明可交易预测能力。

#### 诊断代码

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

#### 解决 A：只使用已知输入列做 lag/rolling（最安全）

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

#### 解决 B：Persistence Baseline

对于波动率预测，直接使用当前已知窗口的已实现波动率预测下一窗口波动率。如果标签本身延迟可见，必须确认标签发布时刻；禁止直接将未来标签当作当前特征。

```python
# 仅示例：FEATS[0] 假设是与 target 同单位的已观测状态。
# 波动率预测中应设成上一窗口已实现的波动率，而非任意特征。
observed_state = FEATS[0]
p_persist = valid[observed_state].fillna(train[observed_state].median())
report("Persistence (if same units)", valid[Y], p_persist)
```

若使用历史 target 构造特征，应按照真实 label_available_time 做 asof join 或延迟更新；固定行 shift 只有在确定每行间隔与标签延迟后才成立。

**答辩**：I would first test persistence, then evaluate whether the additional lag and rolling features provide incremental predictive power.

---

### 10.5 股票之间高度联动：横截面特征、聚类、KNN

#### 现象与假设

个股表现可能由共同市场状态和个股偏离共同决定。不依赖行业标签也能识别相似标的。

#### 诊断代码：训练期的股票相关矩阵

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

#### 解决 A：截面均值、偏离、Rank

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

#### 解决 B：历史相关性确定同类股票（KNN）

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

#### 解决 C：按相关性聚类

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

**进一步思路（相似历史状态）**：把每个已发生的市场时刻表示为整个股票截面的向量，将历史状态存入 NearestNeighbors。对于新时点，在其之前可用的历史窗口寻找相似市场状态，再聚合已知 RV、成交量或 spread；标准化和邻居索引只能用当时可用数据。不要在整张包含未来时刻的矩阵上搜索。

**答辩**：I separate common market conditions from instrument-specific deviations and exploit cross-sectional relationships using information available at prediction time.

---

### 10.6 特征分布随时间改变：Adversarial Validation、Rank

#### 现象与假设

训练期/未来期的特征分布不同，可能是市场状态、数据源或单位变化（covariate shift）；即使特征分布稳定，条件映射也可能漂移（concept drift）。

#### 诊断 A：统计量随日期变化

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
pd.concat([train, valid]).groupby(D)[FEATS[0]].mean().plot(title="Feature mean over dates")
plt.show()
```

#### 诊断 B：Adversarial Validation

用分类器区分早期和晚期。日期 ID、未来目标不做分类特征，否则答案过于显然。按日期分组 CV 避免同一天同时进入分类训练/验证。

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_val_score
try:
    from sklearn.model_selection import StratifiedGroupKFold
except ImportError:
    StratifiedGroupKFold = None

adv = pd.concat([train.assign(domain=0), valid.assign(domain=1)], ignore_index=True)
clf = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("model", RandomForestClassifier(n_estimators=50, max_depth=5,
                                     class_weight="balanced", random_state=0, n_jobs=-1))
])
# 需要两类各有足够日期；日期少时减少 folds
cv = (StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=0)
      if StratifiedGroupKFold is not None else GroupKFold(n_splits=3))
# 确认每折的训练、验证均有两类；不足则减少折数或手工分层分组
splits = list(cv.split(adv[FEATS], adv["domain"], adv[D]))
assert all(adv.iloc[a]["domain"].nunique()==2 and adv.iloc[b]["domain"].nunique()==2
           for a,b in splits), "adjust domain CV splits"
auc = cross_val_score(clf, adv[FEATS], adv["domain"],
                      groups=adv[D], cv=splits, scoring="roc_auc")
clf.fit(adv[FEATS], adv["domain"])
print("Adversarial AUC:", auc, "mean:", np.nanmean(auc))
print(pd.Series(clf.named_steps["model"].feature_importances_,
                index=FEATS).sort_values(ascending=False))
```

AUC 约 0.5 表示该分类器难以区分两期；高 AUC 提示分布漂移，不等同于特征没用。此段默认把 valid 当作诊断开发期；若需要保留盲测，则用开发期间的两个时间段替代 train/valid。

#### 解决：截面相对化（仅在同期完整可见时）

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

### 10.7 预测整体偏高或偏低：Calibration

#### 现象与假设

一个模型即使能够预测相对顺序，也可能在数值上系统性低估/高估，或者预测幅度过小。数据清洗、正则化以及分布变化均可能导致这种现象。

#### 诊断代码：偏差和分箱校准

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

#### 解决：使用开发期校准，后半段检验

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

### 10.8 Ridge 与 LightGBM 表现接近：线性结构、残差诊断

#### 现象与假设

可能信号主要为线性，可能非线性模型欠拟合，或非线性确实存在但当前特征不足。不能仅凭分数接近断言数据是线性的。

#### 诊断代码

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

#### 解决 A：构造少量非线性和交互特征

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

#### 解决 B：用 Ridge 的样本外残差训练第二阶段模型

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

### 10.9 训练分数好而验证分数差：过拟合、泄漏、复杂度

#### 现象与假设

训练集误差低，但样本外表现差。可能是模型记忆训练噪声、存在分布变化、时间切分不正确、特征泄漏或样本重复造成的偏差。

#### 诊断代码

```python
print("Train MAE:", score(train[Y], m_tree.predict(train[FEATS])))
print("Valid MAE:", sc_tree)
print("Generalization gap:", sc_tree-score(train[Y], m_tree.predict(train[FEATS])))
print("Duplicate keys:", df.duplicated([D, T, S]).sum())
print("Suspicious feature correlations:")
print(train[FEATS].corrwith(train[Y]).abs().sort_values(ascending=False).head(10))
```

#### 解决 A：控制树复杂度，比较学习曲线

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

#### 解决 B：特征组消融

```python
# 把危险字段填到 suspect；这里默认空，按题目修改
suspect = []
safe = [c for c in FEATS if c not in suspect]
if safe:
    _, p, s = run(tree, train, valid, safe)
    print("Without suspect features:", s)
```

#### 泄漏排查清单

- 是否按真实时间切分，且重叠未来标签已 purge？
- scaler、填补、特征筛选、聚类是否仅在训练期 fit？
- 是否使用未来数据的 rolling、center=True、bfill、全样本统计？
- 特征的实际到达时间是否早于或等于预测时点？
- 目标编码是否使用时间合法的历史/OOF？
- 面板横截面是否在预测时整批可见？
- 是否重复使用同一个验证集筛选数百种方案？

**答辩**：Before adding regularization, I would audit the validation protocol and feature availability. A large generalization gap is a symptom rather than a definitive diagnosis.

---

### 10.10 两个模型分数相近但残差不同：Ensemble

#### 现象与假设

不同算法可能对不同结构敏感。残差互补意味着融合可能提高稳定性，但低相关不保证融合后的偏差或目标指标一定改善。

#### 诊断与解决代码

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

### 10.11 旧数据加入后分数降低：Non-stationarity、样本加权

#### 现象与假设

更长历史降低了表现，可能因为早期的数据质量、特征尺度和市场结构变化。也可能只是最新窗口恰巧适应某次验证，所以需要多折比较。

#### 解决 A：时间衰减权重（近期样本更重要）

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

样本权重如果是题目指定的评价权重，例如任务给定的 weight，应将其与时间权重的组合视作候选训练方案；评价始终使用题目原始权重。优化 RMSPE 时平方误差的对应权重为 1/y²，但仅适用于目标不为零且遵守题目处理规则。

#### 解决 B：前向回测比较静态、窗口与衰减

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

### 10.12 汇报组织：从发现到结论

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


