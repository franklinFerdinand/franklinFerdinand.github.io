
> Python 3.8.7 · House Prices 练习案例 · 金融时间序列迁移

## 目录

- 01. Data Science 全流程速查表
- 02. EDA 与数据清洗
- 03. 特征工程：表格与时间序列
- 04. 预处理与 Pipeline
- 05. 模型与最少参数
- 06. 完整模板 I：导入、读取、构造特征
- 07. 完整模板 II：数据划分与预处理
- 08. 完整模板 III：模型集合与参数搜索
- 09. 完整模板 IV：实验结果、最优模型
- 10. 特征重要性：统一方法与模型专属方法
- 11. 绘图模板 I：数据与模型对比
- 12. 绘图模板 II：预测、残差、重要性
- 13. 迁移至金融时间序列与分类
- 14. 最终输出与展示检查清单
- 15. 展示图表参考
- 16. 最后记住这套极简骨架

---

## 01. Data Science 全流程速查表

> DATASET INTERVIEW · Python 3.8.7 · House Prices 练习案例

目标：记住一套研究流程和一套通用代码，不背大量模型参数。以下为面试前学习资料；现场遵守禁止使用 AI 的规定，并确认允许携带或查阅的资料。

| 阶段 | 必记操作 | 核心函数 |
| --- | --- | --- |
| 01 数据探索 | 规模、缺失、重复、分布、相关性 | head / info / describe / isna / corr |
| 02 数据清洗 | 转换类型、处理缺失和无穷值 | drop / fillna / astype / replace |
| 03 特征工程 | 交互、比率、分组、滞后、滚动 | groupby / agg / transform / shift / rolling |
| 04 预处理 | 数值填充和标准化、类别 One-Hot | SimpleImputer / StandardScaler / OneHotEncoder |
| 05 组合流程 | 不同列并行，步骤串行 | ColumnTransformer / make_pipeline / Pipeline |
| 06 数据划分 | 独立验证集，训练集内部 CV | train_test_split / KFold / TimeSeriesSplit |
| 07 模型比较 | 基线、线性、树模型、参数搜索 | DummyRegressor / Ridge / Lasso / GridSearchCV |
| 08 最优模型 | 选择、预测、独立评价 | best_estimator_ / predict / mean_squared_error |
| 09 解释诊断 | 重要性、残差、稳健性 | permutation_importance / coef_ / residual |
| 10 结果输出 | 图表、结论、最终预测 | plot / scatter / barh / savefig / to_csv |

### 核心顺序

Raw Data → EDA → Feature Engineering → ColumnTransformer → Pipeline → GridSearchCV → Best Model → 独立验证 → Feature Importance → Tables & Charts

> 数据泄漏原则：只用训练折学习填充统计量、缩放参数、类别编码及其他拟合型变换。金融时间序列只使用预测时刻可获得的信息。

## 02. EDA 与数据清洗

> 先理解数据，再决定处理方式；不要机械地删除缺失或异常值。

| 目的 | 代码 |
| --- | --- |
| 读取 | `pd.read_csv("train.csv") / pd.read_parquet("data.parquet")` |
| 基本信息 | `df.shape; df.dtypes; df.head(); df.info(); df.describe()` |
| 缺失 | `df.isna().sum(); df.isna().mean()` |
| 重复、唯一值 | `df.duplicated().sum(); df.nunique()` |
| 类别分布 | `df[col].value_counts(dropna=False)` |
| 分位数 | `df[col].quantile([.01, .5, .99])` |
| 相关性 | `df.select_dtypes(include=np.number).corr()` |
| 删除与筛选 | `df.drop(columns=["Id"]); df.drop_duplicates(); df.loc[df[col] > 0]` |
| 删除缺失标签 | `df.dropna(subset=[target])` |
| 填充 | `df[col].fillna(0); df[col].fillna("None")` |
| 类型转换 | `df[col].astype(str); pd.to_numeric(df[col], errors="coerce")` |
| 时间与排序 | `pd.to_datetime(df[col]); df.sort_values(["stock_id", "time"])` |
| 无穷值 | `df.replace([np.inf, -np.inf], np.nan)` |
| 异常值截断 | `df[col].clip(lower, upper)` |

### 数据质量表（可直接用于展示）

```python
info = pd.DataFrame({
    "dtype": df.dtypes,
    "missing": df.isna().sum(),
    "missing_pct": df.isna().mean() * 100,
    "unique": df.nunique()
})
display(info.sort_values("missing_pct", ascending=False))
```

> 中位数：df[col].median()；众数：df[col].mode()[0]；分组中位数：df.groupby(g)[col].transform("median")。这些统计量若用于填充，必须只在训练折估计。

## 03. 特征工程：表格与时间序列

| 特征 | 核心代码 | 作用 |
| --- | --- | --- |
| 对数 | `np.log1p(df[col])` | 非负右偏数据 |
| 平方 | `df[col] ** 2` | 非线性 |
| 交互 | `df[a] * df[b]` | 联合影响 |
| 比率 | `df[a] / df[b].replace(0, np.nan)` | 比例关系 |
| 设施存在 | `(df[col] > 0).astype(int)` | 结构性缺失 |
| 缺失指示 | `df[col].isna().astype(int)` | 缺失信号 |
| 分组统计 | `df.groupby(g)[col].transform("mean")` | 分组均值 |
| 截面排名 | `df.groupby(g)[col].rank(pct=True)` | 截面相对位置 |
| 滞后、差分 | `df[col].shift(1); df[col].diff(1)` | 历史变化 |
| 收益率 | `df[col].pct_change()` | 价格变化 |
| 滚动统计 | `df[col].rolling(20).mean() / .std()` | 趋势、波动 |
| 指数移动均值 | `df[col].ewm(span=20).mean()` | 时间衰减 |
| 时间字段 | `df["time"].dt.hour / .dt.dayofweek` | 季节性 |
| 连接和聚合 | `pd.merge(a,b,on=key); df.groupby(g).agg(...)` | 多表、高频转低频 |

### 金融时间序列模板（先按实体、时间排序）

```python
df = df.sort_values(["stock_id", "time"])
g = df.groupby("stock_id")
for lag in [1, 5, 20]:
    df[f"lag_{lag}"] = g["price"].shift(lag)
    df[f"diff_{lag}"] = g["price"].diff(lag)
    df[f"mean_{lag}"] = g["price"].transform(
        lambda x: x.rolling(lag).mean())
    df[f"std_{lag}"] = g["price"].transform(
        lambda x: x.rolling(lag).std())
```

> 若预测时看不到当前价格，滚动特征应先 shift(1)。日内特征必要时按股票及交易日分组；不要跨股票或非预期跨日滚动。

## 04. 预处理与 Pipeline

> 牢记：make_pipeline 串行；ColumnTransformer 分列并行；Pipeline 可手动命名。

| 用途 | 核心调用 |
| --- | --- |
| 数值缺失 | `SimpleImputer(strategy="median")` |
| 类别缺失 | `SimpleImputer(strategy="most_frequent")` |
| 特殊缺失 | `SimpleImputer(strategy="constant", fill_value="Missing")` |
| 缺失指示 | `SimpleImputer(strategy="median", add_indicator=True)` |
| 标准化 | `StandardScaler() / RobustScaler() / MinMaxScaler()` |
| 无序类别 | `OneHotEncoder(handle_unknown="ignore")` |
| 有序类别 | `OrdinalEncoder(categories=[...])；显式设置顺序` |
| 对数变换 | `FunctionTransformer(np.log1p)` |
| 多项式交互 | `PolynomialFeatures(degree=2)` |
| 降维 / 常数列 | `PCA(n_components=10) / VarianceThreshold()` |

```python
from sklearn.preprocessing import FunctionTransformer
num = make_pipeline(
    SimpleImputer(strategy="median"), StandardScaler())
cat = make_pipeline(
    SimpleImputer(strategy="constant", fill_value="Missing"),
    OneHotEncoder(handle_unknown="ignore"))
log_num = make_pipeline(
    SimpleImputer(strategy="median"),
    FunctionTransformer(np.log1p), StandardScaler())
prep = ColumnTransformer([
    ("num", num, num_cols),
    ("cat", cat, cat_cols)
], sparse_threshold=0)
```

可选分支：将数值列分成 normal_cols 和 log_cols，再加入 ("log", log_num, log_cols)。三个列集合不可重复；log1p 仅用于适合该变换的特征。

> 另一种 One-Hot：pd.get_dummies(X) 后用 X_test.reindex(columns=X.columns, fill_value=0) 对齐。正式建模优先使用 OneHotEncoder，避免 CV 中的类别泄漏。

> 常用组合：Imputer → Scaler；Imputer → OneHot；Imputer → Log1p → Scaler；Imputer → PolynomialFeatures → Scaler → Ridge；Imputer → Scaler → PCA → Ridge。

## 05. 模型与最少参数

> 以下为标准化特征、log 房价的初始搜索范围，而非所有数据集的最优参数。

| 模型 | 固定项 | 搜索参数 |
| --- | --- | --- |
| DummyRegressor | strategy="mean" | 无 |
| LinearRegression | 默认 | 无 |
| Ridge | 默认 | alpha: 0.1, 1, 10, 100 |
| Lasso | max_iter=20000 | alpha: 0.0001, 0.001, 0.01 |
| ElasticNet | max_iter=20000 | alpha: 同 Lasso; l1_ratio: 0.5 |
| RandomForestRegressor | n_estimators=200 | max_depth: 5, 10, None; min_samples_leaf: 2, 5 |
| LGBMRegressor | learning_rate=0.05 | n_estimators: 200, 500; num_leaves: 7, 15, 31 |
| XGBRegressor | learning_rate=0.05 | n_estimators: 200, 500; max_depth: 3, 5 |

| 参数 | 含义及方向 |
| --- | --- |
| alpha | 增大 → 正则化更强，系数压缩 |
| l1_ratio | 增大 → 更接近 Lasso |
| n_estimators | 树数量更多，训练更慢 |
| learning_rate | 每轮 Boosting 更新幅度；小值通常需要更多树 |
| max_depth / num_leaves | 增大 → 树更复杂 |
| min_samples_leaf / min_child_samples | 增大 → 叶子需更多样本，通常更强正则 |
| subsample / colsample_bytree | 行 / 特征抽样比例；LightGBM 行抽样还需设置频率 |
| random_state / n_jobs | 固定随机性 / 并行资源 |

> 面试时先用 Dummy + Ridge + Lasso + LightGBM（或 RandomForest），再决定是否添加其他模型。优先建立可靠的验证体系。

## 06. 完整模板 I：导入、读取、构造特征

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import (
    train_test_split, KFold, TimeSeriesSplit, GridSearchCV)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import (
    LinearRegression, Ridge, Lasso, ElasticNet)
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score)
from sklearn.inspection import permutation_importance

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
target = "SalePrice"
X = train.drop(columns=[target, "Id"])
y = np.log(train[target])
X_test = test.drop(columns=["Id"])

def make_features(df):
    df = df.copy()
    df["MSSubClass"] = df["MSSubClass"].astype(str)
    df["HouseAge"] = df["YrSold"] - df["YearBuilt"]
    df["RemodAge"] = df["YrSold"] - df["YearRemodAdd"]
    df["TotalSF"] = (df["TotalBsmtSF"] + df["1stFlrSF"]
                     + df["2ndFlrSF"])
    df["QualityArea"] = df["OverallQual"] * df["GrLivArea"]
    df["HasGarage"] = (df["GarageArea"] > 0).astype(int)
    df["LotArea_log"] = np.log1p(df["LotArea"])
    return df

X = make_features(X)
X_test = make_features(X_test)
X = X.replace([np.inf, -np.inf], np.nan)
X_test = X_test.replace([np.inf, -np.inf], np.nan)
```

> House Prices 目标严格为正，使用 np.log 后预测 log 房价；最终 np.exp 还原。不要将 SalePrice 或由其计算的特征放进 X。单行特征工程可以在划分前执行；拟合统计量的操作不可以。

## 07. 完整模板 II：数据划分与预处理

```python
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42)

num_cols = X_train.select_dtypes(
    include=np.number).columns.tolist()
cat_cols = X_train.select_dtypes(
    exclude=np.number).columns.tolist()

num = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler()
)
cat = make_pipeline(
    SimpleImputer(strategy="constant", fill_value="Missing"),
    OneHotEncoder(handle_unknown="ignore")
)
prep = ColumnTransformer([
    ("num", num, num_cols),
    ("cat", cat, cat_cols)
], sparse_threshold=0)

pipe = Pipeline([
    ("prep", prep),
    ("model", Ridge())
])

cv = KFold(n_splits=3, shuffle=True, random_state=42)
```

### Pipeline 的要点

| 组件 | 解释 |
| --- | --- |
| num | 数值型：填充中位数 → 标准化 |
| cat | 类别型：填充 Missing → One-Hot |
| prep | 两组特征独立变换之后合并 |
| pipe | 预处理与预测模型一起训练 |
| cv | 只在 X_train/y_train 上进行三折交叉验证 |
| X_val | 独立留出集：最终评价、诊断；不反复据此调参 |

> sparse_threshold=0 强制稠密矩阵，适合小数据；大规模 One-Hot 不要盲目使用。树模型不需要标准化，可另建不缩放的预处理器。

## 08. 完整模板 III：模型集合与参数搜索

```python
param_grid = [
    {"model": [DummyRegressor()]},
    {"model": [LinearRegression()]},
    {"model": [Ridge()],
     "model__alpha": [0.1, 1, 10, 100]},
    {"model": [Lasso(max_iter=20000)],
     "model__alpha": [0.0001, 0.001, 0.01]},
    {"model": [ElasticNet(max_iter=20000)],
     "model__alpha": [0.0001, 0.001, 0.01],
     "model__l1_ratio": [0.5]},
    {"model": [RandomForestRegressor(
        n_estimators=200, random_state=42, n_jobs=1)],
     "model__max_depth": [5, 10, None],
     "model__min_samples_leaf": [2, 5]}
]

# Optional, only if packages work in the environment
from lightgbm import LGBMRegressor
param_grid.append({
    "model": [LGBMRegressor(learning_rate=0.05,
        random_state=42, verbosity=-1, n_jobs=1)],
    "model__n_estimators": [200, 500],
    "model__num_leaves": [7, 15, 31]
})

from xgboost import XGBRegressor
param_grid.append({
    "model": [XGBRegressor(learning_rate=0.05,
        random_state=42, n_jobs=1)],
    "model__n_estimators": [200, 500],
    "model__max_depth": [3, 5]
})

search = GridSearchCV(
    pipe, param_grid, cv=cv,
    scoring="neg_root_mean_squared_error",
    return_train_score=True, n_jobs=-1)
search.fit(X_train, y_train)
```

> 记住 model__参数名（双下划线）。此处共 28 组参数，3 折即 84 次拟合，加一次最优模型重拟合。若 LGBM/XGB 不可用，跳过各自 import 和 append；不影响 sklearn 模型。

## 09. 完整模板 IV：实验结果、最优模型

```python
results = pd.DataFrame(search.cv_results_)
results["Model"] = [
    type(p["model"]).__name__ for p in results["params"]]
results["Train_RMSE"] = -results["mean_train_score"]
results["CV_RMSE"] = -results["mean_test_score"]
results["CV_Std"] = results["std_test_score"]
results = results.sort_values("CV_RMSE")
summary = results.drop_duplicates("Model")
cols = ["Model", "params", "Train_RMSE",
        "CV_RMSE", "CV_Std", "mean_fit_time"]
display(results[cols])
display(summary[cols])

print(search.best_params_)
print(-search.best_score_)
best = search.best_estimator_
pred = best.predict(X_val)
rmse = np.sqrt(mean_squared_error(y_val, pred))
mae = mean_absolute_error(y_val, pred)
r2 = r2_score(y_val, pred)
price_mae = mean_absolute_error(np.exp(y_val), np.exp(pred))
print(rmse, mae, r2, price_mae)
```

### 模型比较结果示例（数字为模拟，不是实际测量）

| Model | Train RMSE | CV RMSE | CV Std |
| --- | --- | --- | --- |
| ElasticNet | 0.108 | 0.121 | 0.009 |
| Lasso | 0.110 | 0.123 | 0.010 |
| Ridge | 0.097 | 0.126 | 0.012 |
| LightGBM | 0.067 | 0.130 | 0.014 |
| XGBoost | 0.061 | 0.132 | 0.013 |
| RandomForest | 0.093 | 0.147 | 0.016 |
| OLS | 0.080 | 0.169 | 0.025 |
| Naive | 0.400 | 0.399 | 0.020 |

> 优先比较 CV RMSE，再看 CV Std、训练验证差距、计算成本和解释性。最优模型的独立验证分数与 CV 分数分别报告。

## 10. 特征重要性：统一方法与模型专属方法

| 方法 | 模型 / 解释 |
| --- | --- |
| Coefficient | Ridge / Lasso / OLS：abs(model.coef_) |
| Gain | LightGBM：model.booster_.feature_importance(importance_type="gain") |
| Built-in | RF / XGBoost：model.feature_importances_ |
| Permutation | 任意预测模型：打乱特征后的评分下降 |
| SHAP / Ablation | 进一步解释 / 删除特征后重新验证 |

```python
# Preferred: original columns, before One-Hot
perm = permutation_importance(
    best, X_val, y_val,
    scoring="neg_root_mean_squared_error",
    n_repeats=5, random_state=42)
perm_df = pd.DataFrame({
    "feature": X_val.columns,
    "importance": perm.importances_mean,
    "std": perm.importances_std
}).sort_values("importance", ascending=False)
display(perm_df.head(20))

# Optional: transformed features (requires compatible sklearn)
model = best.named_steps["model"]
if hasattr(model, "coef_"):
    importance = np.abs(model.coef_)
elif hasattr(model, "booster_"):
    importance = model.booster_.feature_importance(
        importance_type="gain")
elif hasattr(model, "feature_importances_"):
    importance = model.feature_importances_
else:
    importance = None
if importance is not None:
    names = best.named_steps["prep"].get_feature_names_out()
    imp_df = pd.DataFrame({"feature": names,
                           "importance": importance})
    display(imp_df.sort_values("importance",
                               ascending=False).head(20))
```

> Permutation importance 使用完整 Pipeline 和原始 X_val，因此 Neighborhood 作为一个整体打乱。重要性 = 打乱后 RMSE - 原始 RMSE。重要性不等于因果；相关特征可相互替代。老版 sklearn 不支持 get_feature_names_out 时，优先使用 Permutation。

## 11. 绘图模板 I：数据与模型对比

| 类型 | 代码 |
| --- | --- |
| 折线、散点 | `plt.plot(x,y); plt.scatter(x,y)` |
| 直方图、柱状图 | `plt.hist(x,bins=30); plt.bar(x,y); plt.barh(x,y)` |
| 箱线与热力图 | `plt.boxplot(x); plt.imshow(matrix)` |
| 参考线、子图 | `plt.axhline(0); plt.axvline(x); plt.subplots(2,2)` |
| 对数坐标、保存 | `plt.xscale("log"); plt.savefig("fig.png", dpi=200)` |

```python
# 1. Target distribution
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].hist(train[target], bins=30); ax[0].set_title("Price")
ax[1].hist(y, bins=30); ax[1].set_title("Log Price")
plt.tight_layout(); plt.show()

# 2. Missing value distribution
missing = train.isna().mean() * 100
missing[missing > 0].nlargest(20).sort_values().plot.barh()
plt.xlabel("Missing %"); plt.tight_layout(); plt.show()

# 3. Correlation heatmap
corr = train.select_dtypes(include=np.number).corr()
cols = corr[target].abs().nlargest(10).index
c = corr.loc[cols, cols]
plt.imshow(c, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar()
plt.xticks(range(len(cols)), cols, rotation=90)
plt.yticks(range(len(cols)), cols)
plt.tight_layout(); plt.show()

# 4. Model comparison
s = summary.sort_values("CV_RMSE", ascending=False)
plt.barh(s["Model"], s["CV_RMSE"], xerr=s["CV_Std"])
plt.xlabel("CV RMSE"); plt.title("Model Comparison")
plt.tight_layout(); plt.savefig("model_comparison.png", dpi=200)
plt.show()
```

> CV 误差条是各折 RMSE 的标准差，不是置信区间。保存图片最好在 show() 之前。

## 12. 绘图模板 II：预测、残差、重要性

```python
# 5. Actual vs Predicted (log scale target)
plt.scatter(y_val, pred, alpha=0.5)
low = min(y_val.min(), pred.min())
high = max(y_val.max(), pred.max())
plt.plot([low, high], [low, high], "--")
plt.xlabel("Actual log price"); plt.ylabel("Predicted log price")
plt.title("Actual vs Predicted")
plt.tight_layout(); plt.savefig("prediction.png", dpi=200)
plt.show()

# 6. Residual diagnosis
residual = y_val - pred
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].hist(residual, bins=30)
ax[0].set_title("Residual Distribution")
ax[1].scatter(pred, residual, alpha=0.5)
ax[1].axhline(0, linestyle="--")
ax[1].set_xlabel("Prediction"); ax[1].set_ylabel("Residual")
plt.tight_layout(); plt.savefig("residual.png", dpi=200)
plt.show()

# 7. Feature importance
top = perm_df.head(15).sort_values("importance")
plt.barh(top["feature"], top["importance"])
plt.xlabel("Permutation Importance")
plt.title("Top Features")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=200)
plt.show()
```

### 每张图必须回答一个研究问题

| 图 | 解释方向 |
| --- | --- |
| 目标分布 | 是否偏态、是否适合变换？ |
| 缺失值图 | 什么缺失是结构性的，什么是真实缺失？ |
| 相关性 | 哪些特征与目标有关系？是否共线？ |
| 模型比较 | 复杂模型是否比基线更好？ |
| 预测散点 | 是否有系统性高估、低估？ |
| 残差 | 是否围绕零、异方差或非线性结构？ |
| 重要性 | 关键特征是否符合经济/业务直觉？ |

## 13. 迁移至金融时间序列与分类

| 项目 | 普通回归 | 时间序列回归 | 分类 |
| --- | --- | --- | --- |
| Baseline | Mean | Zero / History | Most Frequent |
| 线性模型 | Ridge | Ridge | LogisticRegression |
| 树模型 | RF / LGBM / XGB Regressor | 相同回归模型 | 对应 Classifier |
| 划分 | Random | Chronological | Stratified |
| CV | KFold | TimeSeriesSplit | StratifiedKFold |
| 指标 | RMSE / MAE / R2 | RMSE / IC / Rank IC | AUC / F1 / Accuracy |
| 诊断图 | Residual | Performance over time | ROC / Confusion matrix |

| Scoring 字符串 | 方向 |
| --- | --- |
| neg_root_mean_squared_error | RMSE 越低越好 |
| neg_mean_squared_error / neg_mean_absolute_error | 误差越低越好 |
| r2 / accuracy / roc_auc / f1 | 越高越好（按任务选择） |
| neg_log_loss | Loss 越低越好 |

```python
# X, y must already be sorted by time
split = int(len(X) * 0.8)
X_train, X_val = X.iloc[:split], X.iloc[split:]
y_train, y_val = y.iloc[:split], y.iloc[split:]
cv = TimeSeriesSplit(n_splits=3)

# Financial metrics
ic = np.corrcoef(y_val, pred)[0, 1]
rank_ic = pd.Series(np.asarray(y_val)).corr(
    pd.Series(pred), method="spearman")
direction_acc = np.mean(np.sign(y_val) == np.sign(pred))
```

> 多股票面板按唯一时间戳划分，而非按行。未来收益标签窗口重叠时须按标签结束时间设置 gap 或 purging；截面预测应按时间点计算截面 IC，再汇总均值、波动和稳定性。

## 14. 最终输出与展示检查清单

```python
# After model selection and independent evaluation
best.fit(X, y)
test_pred = best.predict(X_test)
submission = pd.DataFrame({
    "Id": test["Id"], "SalePrice": np.exp(test_pred)})
submission.to_csv("submission.csv", index=False)

info = pd.DataFrame({"dtype": train.dtypes,
    "missing": train.isna().sum(),
    "missing_pct": train.isna().mean() * 100,
    "unique": train.nunique()})
info.to_csv("data_quality.csv")
results.to_csv("all_experiments.csv", index=False)
summary.to_csv("model_comparison.csv", index=False)
perm_df.to_csv("feature_importance.csv", index=False)
```

| 交付物 | 内容 | 格式 |
| --- | --- | --- |
| Dataset Overview | 样本量、字段含义、时间跨度 | 表 |
| Data Quality | 缺失、异常与处理方案 | 表 |
| Target Distribution | 目标统计与分布 | 图 |
| Validation Method | 数据划分和防泄漏 | 示意 |
| Model Comparison | 各模型最佳参数和表现 | 表 |
| Feature Importance | 最重要的 10-15 个特征 | 图 |
| Actual vs Predicted | 预测表现 | 图 |
| Residual Analysis | 模型误差和失效区间 | 图 |
| Performance Over Time | 金融预测的稳定性 | 图 |
| Conclusion | 发现、局限、下一步 | 文字 |

> PPT 讲结论，Notebook 证明过程。建议先完成数据质量表、模型对比表、重要性图和预测诊断图，再考虑额外优化。

> 兼容性：模板面向 Python 3.8.7 与常见 sklearn API，但未在面试机器或实际数据上运行。提前检查 sklearn 版本及 LightGBM/XGBoost 安装情况。旧版 API 不支持时使用 Permutation Importance 作为替代。

## 15. 展示图表参考

> 除缺失率图使用此前用户提供的数据，其余皆为模拟数据，仅供理解图表目的。

为保持单个 Markdown 文件独立可读，这里提供 PDF 中八张示例图的生成代码，而非附带外部图片文件。运行即可输出 `example_charts.png`。

```python
import numpy as np
import matplotlib.pyplot as plt
rng=np.random.default_rng(42)
fig, axes=plt.subplots(4,2,figsize=(8.5,9.5),constrained_layout=True)
blue='#267B92'; gray='#7995A3'
for ax in axes.flat:
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.set_axisbelow(True)
    ax.grid(alpha=.12)
price=rng.lognormal(12,.4,1000)
axes[0,0].hist(price,bins=30,color=blue); axes[0,0].set_title('01  Price distribution',loc='left')
axes[0,1].hist(np.log(price),bins=30,color=blue); axes[0,1].set_title('02  Log price distribution',loc='left')
ax=axes[1,0]
names=['PoolQC','MiscFeature','Alley','Fence','MasVnrType','FireplaceQu','LotFrontage']
val=[99.52,96.30,93.77,80.75,59.73,47.26,17.74]
ax.barh(names[::-1],val[::-1],color=blue); ax.set_title('03  Missing values (provided data)',loc='left'); ax.set_xlabel('Missing %',fontsize=8)
ax=axes[1,1]
names=['ElasticNet','Lasso','Ridge','LightGBM','XGBoost','RF','OLS','Naive']
v=[.121,.123,.126,.130,.132,.147,.169,.399]
sd=[.009,.010,.012,.014,.013,.016,.025,.020]
ax.barh(names[::-1],v[::-1],xerr=sd[::-1],color=gray);ax.set_title('04  Model comparison (simulated)',loc='left');ax.set_xlabel('CV RMSE',fontsize=8)
y=rng.normal(12,.4,220); pred=y+rng.normal(0,.13,len(y))
ax=axes[2,0];ax.scatter(y,pred,s=9,alpha=.45,color=blue); lo,hi=min(y.min(),pred.min()),max(y.max(),pred.max());ax.plot([lo,hi],[lo,hi],'--',color=gray);ax.set_title('05  Actual vs predicted',loc='left');ax.set_xlabel('Actual',fontsize=8);ax.set_ylabel('Predicted',fontsize=8)
ax=axes[2,1];ax.scatter(pred,y-pred,s=9,alpha=.45,color=blue);ax.axhline(0,ls='--',color=gray);ax.set_title('06  Residual diagnosis',loc='left');ax.set_xlabel('Predicted',fontsize=8);ax.set_ylabel('Residual',fontsize=8)
ax=axes[3,0]; names=['OverallQual','GrLivArea','Neighborhood','TotalSF','HouseAge','GarageCars'];v=[.110,.075,.051,.042,.027,.015];ax.barh(names[::-1],v[::-1],color=blue);ax.set_title('07  Permutation importance',loc='left')
ax=axes[3,1]; t=np.arange(20);ax.plot(t,.12+rng.normal(0,.014,20),marker='.',color=blue);ax.set_title('08  Performance over time',loc='left');ax.set_xlabel('Period',fontsize=8);ax.set_ylabel('RMSE',fontsize=8)
fig.savefig('example_charts.png', dpi=170)
plt.show()
```

> 正式展示时，用实际验证结果替换示例图，并注明评价指标、样本范围及验证方式。

## 16. 最后记住这套极简骨架

> 面试前闭卷练习：从空白 Notebook 写出下面的结构。

```python
# 1. Feature engineering
X = make_features(X)

# 2. Preprocessing
num = make_pipeline(
    SimpleImputer(strategy="median"), StandardScaler())
cat = make_pipeline(
    SimpleImputer(strategy="constant", fill_value="Missing"),
    OneHotEncoder(handle_unknown="ignore"))
prep = ColumnTransformer([
    ("num", num, num_cols), ("cat", cat, cat_cols)
], sparse_threshold=0)

# 3. Pipeline + search
pipe = Pipeline([("prep", prep), ("model", Ridge())])
search = GridSearchCV(pipe, param_grid, cv=cv,
                      scoring="neg_root_mean_squared_error")
search.fit(X_train, y_train)

# 4. Best model and evaluation
best = search.best_estimator_
pred = best.predict(X_val)
rmse = np.sqrt(mean_squared_error(y_val, pred))

# 5. Importance and visualization
imp = permutation_importance(best, X_val, y_val,
    scoring="neg_root_mean_squared_error")
plt.scatter(y_val, pred)
plt.show()
```

| 类别 | 必记函数 |
| --- | --- |
| Pandas | groupby / agg / transform / shift / rolling / merge |
| 预处理 | SimpleImputer / StandardScaler / OneHotEncoder |
| 流程 | make_pipeline / ColumnTransformer / Pipeline |
| 划分 | train_test_split / KFold / TimeSeriesSplit |
| 模型 | Ridge / Lasso / RandomForestRegressor / LGBMRegressor |
| 搜索与结果 | GridSearchCV / fit / predict / best_estimator_ / cv_results_ |
| 解释与图 | permutation_importance / plot / scatter / hist / barh |

> 关键能力不是背参数，而是理解数据、提出假设、正确验证、解释结果。
