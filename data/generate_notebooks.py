import json
import os

BASE = "/Users/kenokizono/Code/distributed_ml_snowflake_handson/notebooks"

def md(src): return {"cell_type": "markdown", "metadata": {}, "source": src.split("\n")}
def code(src): return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.split("\n")}
def nb(cells, path):
    obj = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.10.0"}}, "nbformat": 4, "nbformat_minor": 5}
    with open(os.path.join(BASE, path), "w") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    print(f"  wrote {path}")

# ====== 01_data_exploration ======
nb([
md("""# Section 1: データ探索（Data Exploration）

## 🎯 このセクションの目標
- 店舗マスタと日次売上データの構造を理解する
- 売上の**季節性**、**曜日効果**、**トレンド**を確認する
- 店舗タイプ・地域別の売上傾向を把握する
- 学習データと予測対象期間を定義する

## 📋 シナリオ
**あなたは小売チェーン「Snow Mart」のデータサイエンティストです。**
各店舗の日次売上を予測し、仕入れ計画の最適化を目指しています。"""),

md("---\n## 1.1 環境設定"),

code("""import warnings
warnings.filterwarnings('ignore')

from snowflake.snowpark.context import get_active_session
from snowflake.snowpark import functions as F
from snowflake.snowpark.types import *
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

session = get_active_session()
session.use_database("DIST_ML_HOL_DB")
session.use_schema("RAW_DATA")
session.use_warehouse("DIST_ML_HOL_WH")

print("✅ 環境設定完了")"""),

md("---\n## 1.2 店舗データの確認"),

code("""stores = session.table("STORES")
print(f"店舗数: {stores.count()}")
stores.show()"""),

code("""print("=== 店舗タイプ別分布 ===")
stores.group_by("STORE_TYPE").count().show()

print("=== 地域別分布 ===")
stores.group_by("REGION").count().show()"""),

md("---\n## 1.3 売上データの確認"),

code("""sales = session.table("DAILY_SALES")
print(f"売上レコード数: {sales.count():,}")
print(f"カラム: {sales.columns}")
sales.show(5)"""),

code("""date_range = sales.select(
    F.min("SALE_DATE").alias("MIN_DATE"),
    F.max("SALE_DATE").alias("MAX_DATE")
).collect()[0]
print(f"期間: {date_range['MIN_DATE']} 〜 {date_range['MAX_DATE']}")

print("\\n=== 売上金額の統計 ===")
sales.select(
    F.round(F.mean("DAILY_SALES_AMOUNT"), 2).alias("平均"),
    F.round(F.stddev("DAILY_SALES_AMOUNT"), 2).alias("標準偏差"),
    F.min("DAILY_SALES_AMOUNT").alias("最小"),
    F.max("DAILY_SALES_AMOUNT").alias("最大")
).show()"""),

md("---\n## 1.4 売上トレンドの可視化"),

code("""monthly_sales = sales.with_column(
    "YEAR_MONTH", F.date_trunc("MONTH", F.col("SALE_DATE"))
).group_by("YEAR_MONTH").agg(
    F.sum("DAILY_SALES_AMOUNT").alias("TOTAL_SALES")
).sort("YEAR_MONTH").to_pandas()

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(monthly_sales["YEAR_MONTH"], monthly_sales["TOTAL_SALES"], marker='o')
ax.axvline(pd.Timestamp("2024-07-01"), color='red', linestyle='--', label='予測期間開始')
ax.set_title("月別売上合計")
ax.set_ylabel("売上合計")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()"""),

code("""dow_sales = sales.with_column(
    "DOW", F.dayofweek(F.col("SALE_DATE"))
).group_by("DOW").agg(
    F.round(F.mean("DAILY_SALES_AMOUNT"), 2).alias("AVG_SALES")
).sort("DOW").to_pandas()

dow_labels = ["月", "火", "水", "木", "金", "土", "日"]
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(dow_labels, dow_sales["AVG_SALES"], color=['steelblue']*5 + ['coral']*2)
ax.set_title("曜日別 平均売上")
ax.set_ylabel("平均売上")
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()"""),

md("---\n## 1.5 店舗タイプ別の売上比較"),

code("""store_type_sales = sales.join(
    stores.select("STORE_ID", "STORE_TYPE"), on="STORE_ID"
).group_by("STORE_TYPE").agg(
    F.round(F.mean("DAILY_SALES_AMOUNT"), 2).alias("AVG_DAILY_SALES"),
    F.round(F.sum("DAILY_SALES_AMOUNT"), 0).alias("TOTAL_SALES")
).sort(F.col("AVG_DAILY_SALES").desc())

print("=== 店舗タイプ別 売上 ===")
store_type_sales.show()"""),

md("""---
## 1.6 期間の定義

| 期間 | 用途 |
|------|------|
| 2023年1月〜2024年6月 | **学習データ**（特徴量計算 + モデル学習） |
| 2024年7月〜2024年12月 | **予測対象**（テスト・推論） |

> 💡 各店舗ごとに個別のモデルを学習することで、店舗固有のパターンを捉えます。"""),

code("""TRAIN_END = "2024-06-30"
TEST_START = "2024-07-01"

train_count = sales.filter(F.col("SALE_DATE") <= TRAIN_END).count()
test_count = sales.filter(F.col("SALE_DATE") >= TEST_START).count()

print(f"学習データ: {train_count:,} レコード（〜{TRAIN_END}）")
print(f"テストデータ: {test_count:,} レコード（{TEST_START}〜）")
print(f"\\n店舗数: {stores.count()} → 各店舗ごとにモデルを学習します")"""),

md("""---
## ✅ Section 1 完了！

### 確認したこと
- 20店舗 × 731日分の日次売上データ
- **季節性**（12月↑、7-8月↓）、**曜日効果**（週末↑）を確認
- 店舗タイプにより売上規模が大きく異なる

### 次のステップ
**Section 2: Feature Engineering** で、学習用の特徴量を作成します。

➡️ `02_FEATURE_ENGINEERING` Notebookに進んでください"""),
], "01_data_exploration.ipynb")

# ====== 02_feature_engineering ======
nb([
md("""# Section 2: 特徴量エンジニアリング（Feature Engineering）

## 🎯 このセクションの目標
- 時系列予測に必要な**特徴量**を設計・作成する
- ラグ特徴量、ローリング統計量、カレンダー特徴量を計算する
- 学習データとテストデータを分割してテーブルに保存する"""),

md("---\n## 2.1 環境設定"),

code("""import warnings
warnings.filterwarnings('ignore')

from snowflake.snowpark.context import get_active_session
from snowflake.snowpark import functions as F
from snowflake.snowpark import Window
from snowflake.snowpark.types import *
import pandas as pd

session = get_active_session()
session.use_database("DIST_ML_HOL_DB")
session.use_warehouse("DIST_ML_HOL_WH")

print("✅ 環境設定完了")"""),

md("---\n## 2.2 元データの読み込み"),

code("""sales = session.table("RAW_DATA.DAILY_SALES")
stores = session.table("RAW_DATA.STORES")
print(f"売上データ: {sales.count():,} 件")
print(f"店舗数: {stores.count()} 件")"""),

md("""---
## 2.3 特徴量の設計

| カテゴリ | 特徴量 | 説明 |
|---------|--------|------|
| ラグ | LAG_1, LAG_7, LAG_14, LAG_28 | 過去N日前の売上 |
| ローリング | ROLLING_7_MEAN, ROLLING_7_STD | 過去7日の平均・標準偏差 |
| ローリング | ROLLING_28_MEAN | 過去28日の平均 |
| カレンダー | DAY_OF_WEEK, MONTH, IS_WEEKEND | 曜日・月・週末フラグ |
| 外部 | IS_HOLIDAY, TEMPERATURE, IS_RAINY | 休日・気温・降雨 |"""),

code("""w = Window.partition_by("STORE_ID").order_by("SALE_DATE")

featured = sales.with_column("LAG_1", F.lag("DAILY_SALES_AMOUNT", 1).over(w)) \\
    .with_column("LAG_7", F.lag("DAILY_SALES_AMOUNT", 7).over(w)) \\
    .with_column("LAG_14", F.lag("DAILY_SALES_AMOUNT", 14).over(w)) \\
    .with_column("LAG_28", F.lag("DAILY_SALES_AMOUNT", 28).over(w))

w7 = Window.partition_by("STORE_ID").order_by("SALE_DATE").rows_between(-7, -1)
w28 = Window.partition_by("STORE_ID").order_by("SALE_DATE").rows_between(-28, -1)

featured = featured \\
    .with_column("ROLLING_7_MEAN", F.round(F.avg("DAILY_SALES_AMOUNT").over(w7), 2)) \\
    .with_column("ROLLING_7_STD", F.round(F.stddev("DAILY_SALES_AMOUNT").over(w7), 2)) \\
    .with_column("ROLLING_28_MEAN", F.round(F.avg("DAILY_SALES_AMOUNT").over(w28), 2))

featured = featured \\
    .with_column("DAY_OF_WEEK", F.dayofweek(F.col("SALE_DATE"))) \\
    .with_column("MONTH", F.month(F.col("SALE_DATE"))) \\
    .with_column("IS_WEEKEND", F.when(F.dayofweek(F.col("SALE_DATE")) >= 5, 1).otherwise(0))

print("✅ 特徴量を計算しました")
print(f"カラム数: {len(featured.columns)}")"""),

md("---\n## 2.4 欠損値の除去とテーブル保存"),

code("""clean = featured.filter(F.col("LAG_28").is_not_null())
print(f"欠損値除去後: {clean.count():,} 件（LAG_28のためにデータ開始28日分を除去）")"""),

code("""TRAIN_END = "2024-06-30"
TEST_START = "2024-07-01"

train_data = clean.filter(F.col("SALE_DATE") <= TRAIN_END)
test_data = clean.filter(F.col("SALE_DATE") >= TEST_START)

train_data.write.save_as_table("FEATURES.TRAIN_DATA", mode="overwrite")
test_data.write.save_as_table("FEATURES.TEST_DATA", mode="overwrite")

print(f"✅ 学習データ: {train_data.count():,} 件 → FEATURES.TRAIN_DATA")
print(f"✅ テストデータ: {test_data.count():,} 件 → FEATURES.TEST_DATA")"""),

code("""session.table("FEATURES.TRAIN_DATA").select(
    "STORE_ID", "SALE_DATE", "DAILY_SALES_AMOUNT",
    "LAG_1", "LAG_7", "ROLLING_7_MEAN", "DAY_OF_WEEK", "IS_WEEKEND"
).show(5)"""),

md("---\n## 2.5 店舗別データ件数の確認"),

code("""store_counts = session.table("FEATURES.TRAIN_DATA").group_by("STORE_ID").count().sort("STORE_ID")
print("=== 店舗別 学習データ件数 ===")
store_counts.show(20)
print(f"\\n全店舗が同じ件数 → 分散学習に適した形です")"""),

md("""---
## ✅ Section 2 完了！

### 作成したもの
- **FEATURES.TRAIN_DATA** — 学習データ（2023年2月〜2024年6月）
- **FEATURES.TEST_DATA** — テストデータ（2024年7月〜2024年12月）

### 作成した特徴量
- ラグ特徴量（1日、7日、14日、28日）
- ローリング統計量（7日平均/標準偏差、28日平均）
- カレンダー特徴量（曜日、月、週末フラグ）
- 外部特徴量（休日、気温、降雨）

### 次のステップ
**Section 3: Single Store Model** で、まず1店舗だけでモデルを学習します。

➡️ `03_SINGLE_STORE_MODEL` Notebookに進んでください"""),
], "02_feature_engineering.ipynb")

# ====== 03_single_store_model ======
nb([
md("""# Section 3: 単一店舗モデル（Single Store Model）

## 🎯 このセクションの目標
- **1店舗だけ**でXGBoostモデルを学習する（分散学習の前にまず単一モデルの感覚をつかむ）
- モデルの性能を評価する（RMSE, MAE）
- Feature Importanceを確認する

> 💡 Section 4 では、これを**20店舗同時に**分散学習します！"""),

md("---\n## 3.1 環境設定"),

code("""import warnings
warnings.filterwarnings('ignore')

from snowflake.snowpark.context import get_active_session
from snowflake.snowpark import functions as F
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

session = get_active_session()
session.use_database("DIST_ML_HOL_DB")
session.use_warehouse("DIST_ML_HOL_WH")

print("✅ 環境設定完了")"""),

md("---\n## 3.2 1店舗分のデータを取得"),

code("""TARGET_STORE = "STORE_001"

train_all = session.table("FEATURES.TRAIN_DATA")
store_train = train_all.filter(F.col("STORE_ID") == TARGET_STORE).to_pandas()
print(f"店舗: {TARGET_STORE}")
print(f"学習データ: {len(store_train):,} 件")"""),

code("""FEATURE_COLS = [
    "LAG_1", "LAG_7", "LAG_14", "LAG_28",
    "ROLLING_7_MEAN", "ROLLING_7_STD", "ROLLING_28_MEAN",
    "DAY_OF_WEEK", "MONTH", "IS_WEEKEND",
    "IS_HOLIDAY", "TEMPERATURE", "IS_RAINY"
]
TARGET_COL = "DAILY_SALES_AMOUNT"

X_train = store_train[FEATURE_COLS]
y_train = store_train[TARGET_COL]
print(f"特徴量数: {len(FEATURE_COLS)}")"""),

md("---\n## 3.3 XGBoostモデルの学習"),

code("""model = xgb.XGBRegressor(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

print("🔄 モデル学習中...")
model.fit(X_train, y_train)
print("✅ 学習完了！")"""),

md("---\n## 3.4 テストデータで評価"),

code("""test_all = session.table("FEATURES.TEST_DATA")
store_test = test_all.filter(F.col("STORE_ID") == TARGET_STORE).to_pandas()

X_test = store_test[FEATURE_COLS]
y_test = store_test[TARGET_COL]

y_pred = model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)

print("=" * 50)
print(f"📊 {TARGET_STORE} の評価結果")
print("=" * 50)
print(f"  RMSE: {rmse:.2f}")
print(f"  MAE:  {mae:.2f}")
print(f"  平均売上: {y_test.mean():.2f}")
print(f"  MAPE: {(np.abs(y_test - y_pred) / y_test).mean() * 100:.1f}%")
print("=" * 50)"""),

md("---\n## 3.5 予測 vs 実績の可視化"),

code("""fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(store_test["SALE_DATE"], y_test, label="実績", alpha=0.8)
ax.plot(store_test["SALE_DATE"], y_pred, label="予測", alpha=0.8)
ax.set_title(f"{TARGET_STORE} - 売上予測 vs 実績（2024年後半）")
ax.set_ylabel("日次売上")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()"""),

md("---\n## 3.6 Feature Importance"),

code("""importance = pd.DataFrame({
    'feature': FEATURE_COLS,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=True)

fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(importance['feature'], importance['importance'], color='steelblue')
ax.set_xlabel('Importance (Gain)')
ax.set_title(f'{TARGET_STORE} - Feature Importance')
ax.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.show()"""),

md("""---
## 3.7 課題: これを20店舗分繰り返す？

```python
# こういうループを書く？ 🤔
for store_id in all_store_ids:
    store_data = train_data.filter(store_id)
    model = train_model(store_data)
    save_model(model)
    # ... これでは時間がかかりすぎる！
```

### 問題点
- 20店舗を**逐次処理** → 時間がかかる ⏱️
- メモリに全データを載せる → スケールしない 💥
- モデルの保存・管理が煩雑 📁

### 解決策
**ManyModelTraining（分散パーティション関数）** を使えば、
**20店舗分のモデルを自動で並列学習**できます！ 🚀

➡️ `04_DISTRIBUTED_TRAINING` Notebookに進んでください"""),
], "03_single_store_model.ipynb")

# ====== 04_distributed_training ======
nb([
md("""# Section 4: 分散学習（Distributed Training with ManyModelTraining）🚀

## 🎯 このセクションの目標
- **ManyModelTraining** で20店舗分のモデルを**並列学習**する
- DPF（Distributed Partition Function）の仕組みを理解する
- 学習したモデルを確認・検証する

## 💡 ManyModelTrainingとは？

```
従来のアプローチ:
  🖥️ 店舗1学習 → 店舗2学習 → ... → 店舗20学習 → 完了（遅い😢）

ManyModelTraining:
  🖥️🖥️🖥️🖥️ 全店舗を同時に学習 → 完了（速い🚀）
```

- データを `partition_by` で自動分割
- 各パーティションで独立にモデルを学習
- モデルは自動でSnowflakeステージに保存
- コンテナランタイム上で並列実行"""),

md("---\n## 4.1 環境設定"),

code("""import warnings
warnings.filterwarnings('ignore')

from snowflake.snowpark.context import get_active_session
from snowflake.snowpark import functions as F
import pandas as pd
import numpy as np

session = get_active_session()
session.use_database("DIST_ML_HOL_DB")
session.use_warehouse("DIST_ML_HOL_WH")

print("✅ 環境設定完了")"""),

md("""---
## 4.2 学習関数の定義

ManyModelTrainingに渡す学習関数を定義します。

この関数は **各店舗ごとに自動で呼び出されます**。

```python
def train_func(data_connector, context):
    # data_connector → その店舗のデータにアクセス
    # context.partition_id → 店舗ID（例: "STORE_001"）
    # return model → 自動でステージに保存される
```"""),

code("""FEATURE_COLS = [
    "LAG_1", "LAG_7", "LAG_14", "LAG_28",
    "ROLLING_7_MEAN", "ROLLING_7_STD", "ROLLING_28_MEAN",
    "DAY_OF_WEEK", "MONTH", "IS_WEEKEND",
    "IS_HOLIDAY", "TEMPERATURE", "IS_RAINY"
]
TARGET_COL = "DAILY_SALES_AMOUNT"

def train_store_model(data_connector, context):
    from xgboost import XGBRegressor
    from sklearn.metrics import mean_squared_error
    import numpy as np
    import json

    df = data_connector.to_pandas()
    store_id = context.partition_id
    print(f"🔄 学習開始: {store_id} ({len(df)} 件)")

    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    model = XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
    model.fit(X, y)

    y_pred = model.predict(X)
    train_rmse = np.sqrt(mean_squared_error(y, y_pred))

    metrics = {
        "store_id": store_id,
        "train_rmse": round(float(train_rmse), 2),
        "train_samples": len(df),
        "feature_count": len(FEATURE_COLS)
    }
    context.upload_to_stage(metrics, "train_metrics.json",
        write_function=lambda obj, path: json.dump(obj, open(path, 'w')))

    print(f"✅ 学習完了: {store_id} (Train RMSE: {train_rmse:.2f})")
    return model

print("✅ 学習関数を定義しました")"""),

md("""---
## 4.3 ManyModelTrainingの実行

ここがハンズオンの **メインイベント** です！🎉

20店舗分のモデルを **一気に並列学習** します。"""),

code("""from snowflake.ml.modeling.distributors.many_model import ManyModelTraining

train_data = session.table("FEATURES.TRAIN_DATA")
print(f"学習データ: {train_data.count():,} 件")

trainer = ManyModelTraining(
    train_func=train_store_model,
    stage_name="MODELS.MODEL_STAGE"
)

print("🚀 分散学習を開始します...")
training_run = trainer.run(
    partition_by="STORE_ID",
    snowpark_dataframe=train_data,
    run_id="store_models_v1",
    on_existing_artifacts="overwrite"
)

final_status = training_run.wait()
print(f"\\n🏁 学習完了！ ステータス: {final_status}")"""),

md("---\n## 4.4 学習結果の確認"),

code("""from snowflake.ml.modeling.distributors.distributed_partition_function.entities import RunStatus
import json

if final_status == RunStatus.SUCCESS:
    print("=" * 60)
    print("📊 全店舗の学習結果")
    print("=" * 60)

    all_metrics = []
    for partition_id in sorted(training_run.partition_details.keys()):
        details = training_run.partition_details[partition_id]
        metrics = details.stage_artifacts_manager.get(
            "train_metrics.json",
            read_function=lambda path: json.load(open(path, 'r'))
        )
        all_metrics.append(metrics)
        print(f"  {metrics['store_id']}: Train RMSE = {metrics['train_rmse']:.2f} ({metrics['train_samples']} samples)")

    print("=" * 60)
    avg_rmse = np.mean([m['train_rmse'] for m in all_metrics])
    print(f"  平均 Train RMSE: {avg_rmse:.2f}")
    print(f"  学習済みモデル数: {len(all_metrics)}")
    print("=" * 60)
else:
    print(f"⚠️ 学習に問題がありました: {final_status}")
    for pid, details in training_run.partition_details.items():
        if details.status != "DONE":
            print(f"  {pid}: {details.status}")"""),

md("---\n## 4.5 学習済みモデルの取得テスト"),

code("""test_model = training_run.get_model("STORE_001")
print(f"✅ STORE_001 のモデルを取得しました")
print(f"   モデルタイプ: {type(test_model).__name__}")
print(f"   n_estimators: {test_model.n_estimators}")
print(f"   max_depth: {test_model.max_depth}")"""),

md("""---
## 4.6 モデルの永続化

ManyModelTrainingは自動でモデルをステージに保存しています。
セッションが切れても、後から復元できます。

```python
# 別のセッションからモデルを復元
restored_run = ManyModelTraining.restore_from("store_models_v1", "MODELS.MODEL_STAGE")
model = restored_run.get_model("STORE_001")
```"""),

md("""---
## ✅ Section 4 完了！

### 学んだこと
- **ManyModelTraining** で20店舗のモデルを並列学習
- 学習関数 `(data_connector, context)` のシグネチャ
- `partition_by="STORE_ID"` でデータ自動分割
- モデルの自動保存・取得・メトリクス管理

### 比較
| アプローチ | 方法 | スケーラビリティ |
|-----------|------|----------------|
| Section 3 | 1店舗ずつ手動で学習 | ❌ 20店舗で20倍の時間 |
| Section 4 | ManyModelTraining | ✅ 並列で一気に学習 |

### 次のステップ
**Section 5: Distributed Inference** で、学習済みモデルを使って予測します。

➡️ `05_DISTRIBUTED_INFERENCE` Notebookに進んでください"""),
], "04_distributed_training.ipynb")

# ====== 05_distributed_inference ======
nb([
md("""# Section 5: 分散推論（Distributed Inference）

## 🎯 このセクションの目標
- **ManyModelInference** で全店舗の予測を並列実行する
- 各店舗の予測精度を評価する
- 予測結果をテーブルに保存する"""),

md("---\n## 5.1 環境設定"),

code("""import warnings
warnings.filterwarnings('ignore')

from snowflake.snowpark.context import get_active_session
from snowflake.snowpark import functions as F
import pandas as pd
import numpy as np

session = get_active_session()
session.use_database("DIST_ML_HOL_DB")
session.use_warehouse("DIST_ML_HOL_WH")

print("✅ 環境設定完了")"""),

md("""---
## 5.2 推論関数の定義

ManyModelInferenceに渡す推論関数を定義します。

```python
def inference_func(data_connector, model, context):
    # data_connector → その店舗のテストデータ
    # model → 学習済みモデル（自動でロードされる）
    # context → パーティション情報
```"""),

code("""FEATURE_COLS = [
    "LAG_1", "LAG_7", "LAG_14", "LAG_28",
    "ROLLING_7_MEAN", "ROLLING_7_STD", "ROLLING_28_MEAN",
    "DAY_OF_WEEK", "MONTH", "IS_WEEKEND",
    "IS_HOLIDAY", "TEMPERATURE", "IS_RAINY"
]
TARGET_COL = "DAILY_SALES_AMOUNT"

def predict_store_sales(data_connector, model, context):
    from sklearn.metrics import mean_squared_error, mean_absolute_error
    import numpy as np
    import json

    df = data_connector.to_pandas()
    store_id = context.partition_id
    print(f"🔄 推論開始: {store_id} ({len(df)} 件)")

    X = df[FEATURE_COLS]
    y_true = df[TARGET_COL]

    predictions = model.predict(X)

    rmse = np.sqrt(mean_squared_error(y_true, predictions))
    mae = mean_absolute_error(y_true, predictions)
    mape = (np.abs(y_true - predictions) / y_true).mean() * 100

    results = df.copy()
    results["PREDICTED_SALES"] = predictions
    results["PREDICTION_ERROR"] = predictions - y_true.values

    with context.with_session() as session:
        results_df = session.create_dataframe(results)
        results_df.write.mode("append").save_as_table("DIST_ML_HOL_DB.PREDICTIONS.STORE_PREDICTIONS")

    metrics = {
        "store_id": store_id,
        "test_rmse": round(float(rmse), 2),
        "test_mae": round(float(mae), 2),
        "test_mape": round(float(mape), 1),
        "test_samples": len(df)
    }
    context.upload_to_stage(metrics, "test_metrics.json",
        write_function=lambda obj, path: json.dump(obj, open(path, 'w')))

    print(f"✅ 推論完了: {store_id} (RMSE: {rmse:.2f}, MAPE: {mape:.1f}%)")
    return predictions

print("✅ 推論関数を定義しました")"""),

md("---\n## 5.3 予測テーブルの初期化"),

code("""session.sql("CREATE OR REPLACE TABLE PREDICTIONS.STORE_PREDICTIONS (STORE_ID VARCHAR, SALE_DATE DATE, DAILY_SALES_AMOUNT FLOAT, DAILY_ITEM_COUNT INT, IS_HOLIDAY INT, TEMPERATURE FLOAT, IS_RAINY INT, LAG_1 FLOAT, LAG_7 FLOAT, LAG_14 FLOAT, LAG_28 FLOAT, ROLLING_7_MEAN FLOAT, ROLLING_7_STD FLOAT, ROLLING_28_MEAN FLOAT, DAY_OF_WEEK INT, MONTH INT, IS_WEEKEND INT, PREDICTED_SALES FLOAT, PREDICTION_ERROR FLOAT)").collect()
print("✅ 予測テーブルを作成しました")"""),

md("---\n## 5.4 ManyModelInferenceの実行"),

code("""from snowflake.ml.modeling.distributors.many_model import ManyModelInference

test_data = session.table("FEATURES.TEST_DATA")
print(f"テストデータ: {test_data.count():,} 件")

inference = ManyModelInference(
    inference_func=predict_store_sales,
    stage_name="MODELS.MODEL_STAGE",
    training_run_id="store_models_v1"
)

print("🚀 分散推論を開始します...")
inference_run = inference.run(
    partition_by="STORE_ID",
    snowpark_dataframe=test_data,
    run_id="store_predictions_v1",
    on_existing_artifacts="overwrite"
)

final_status = inference_run.wait()
print(f"\\n🏁 推論完了！ ステータス: {final_status}")"""),

md("---\n## 5.5 全店舗の評価結果"),

code("""from snowflake.ml.modeling.distributors.distributed_partition_function.entities import RunStatus
import json

if final_status == RunStatus.SUCCESS:
    print("=" * 70)
    print(f"{'店舗ID':<12} {'RMSE':>8} {'MAE':>8} {'MAPE(%)':>8} {'件数':>6}")
    print("-" * 70)

    all_metrics = []
    for partition_id in sorted(inference_run.partition_details.keys()):
        details = inference_run.partition_details[partition_id]
        m = details.stage_artifacts_manager.get(
            "test_metrics.json",
            read_function=lambda path: json.load(open(path, 'r'))
        )
        all_metrics.append(m)
        print(f"  {m['store_id']:<12} {m['test_rmse']:>8.2f} {m['test_mae']:>8.2f} {m['test_mape']:>7.1f}% {m['test_samples']:>6}")

    print("=" * 70)
    avg_rmse = np.mean([m['test_rmse'] for m in all_metrics])
    avg_mape = np.mean([m['test_mape'] for m in all_metrics])
    print(f"  {'平均':<12} {avg_rmse:>8.2f} {'':>8} {avg_mape:>7.1f}%")
    print("=" * 70)

    metrics_df = session.create_dataframe(pd.DataFrame(all_metrics))
    metrics_df.write.save_as_table("PREDICTIONS.MODEL_METRICS", mode="overwrite")
    print("\\n✅ メトリクスを PREDICTIONS.MODEL_METRICS に保存しました")"""),

md("---\n## 5.6 予測結果の確認"),

code("""predictions = session.table("PREDICTIONS.STORE_PREDICTIONS")
print(f"予測結果: {predictions.count():,} 件")

predictions.select(
    "STORE_ID", "SALE_DATE", "DAILY_SALES_AMOUNT", "PREDICTED_SALES", "PREDICTION_ERROR"
).sort("STORE_ID", "SALE_DATE").show(10)"""),

md("""---
## ✅ Section 5 完了！

### 学んだこと
- **ManyModelInference** で全店舗の予測を並列実行
- 推論関数 `(data_connector, model, context)` のシグネチャ
- `training_run_id` で学習済みモデルを自動ロード
- `context.with_session()` でテーブルへの書き込み

### 作成したもの
- **PREDICTIONS.STORE_PREDICTIONS** — 全店舗の予測結果
- **PREDICTIONS.MODEL_METRICS** — 全店舗の評価メトリクス

### 次のステップ
**Section 6: Dashboard** で、Streamlitアプリで予測結果を可視化します。

➡️ `06_DASHBOARD_APP` Notebookに進んでください"""),
], "05_distributed_inference.ipynb")

# ====== 06_dashboard_app ======
nb([
md("""# Section 6: ダッシュボード（Streamlit App）

## 🎯 このセクションの目標
- 予測結果を可視化するStreamlitアプリを作成する
- 店舗別の予測精度・トレンドをインタラクティブに確認する"""),

md("---\n## 6.1 Streamlitアプリの作成\n\n以下のSQLセルを実行して、Streamlitアプリを作成します。"),

{"cell_type": "code", "execution_count": None, "metadata": {"language": "sql"}, "outputs": [], "source": [
    "ALTER GIT REPOSITORY DIST_ML_HOL_DB.PUBLIC.DIST_ML_REPO FETCH;\n",
    "\n",
    "CREATE OR REPLACE STREAMLIT DIST_ML_HOL_DB.PREDICTIONS.DEMAND_FORECAST_VIEWER\n",
    "  ROOT_LOCATION = '@DIST_ML_HOL_DB.PUBLIC.DIST_ML_REPO/branches/main/streamlit'\n",
    "  MAIN_FILE = '/demand_forecast_viewer.py'\n",
    "  QUERY_WAREHOUSE = DIST_ML_HOL_WH;\n",
    "\n",
    "GRANT USAGE ON STREAMLIT DIST_ML_HOL_DB.PREDICTIONS.DEMAND_FORECAST_VIEWER TO ROLE DIST_ML_HOL_ROLE;\n",
    "\n",
    "SELECT '🎉 Demand Forecast Viewer 作成完了！' AS STATUS;"
]},

md("""---
## 6.2 アプリの確認

**Snowsight → Projects → Streamlit → DEMAND_FORECAST_VIEWER** を開いてください。

### アプリの機能
- 📊 **全店舗サマリー**: 全店舗のRMSE・MAPEを一覧表示
- 🔍 **店舗別詳細**: 予測 vs 実績のグラフ、エラー分布
- 🗺️ **地域別分析**: 地域ごとの精度比較"""),

md("""---
## ✅ ハンズオン完了！🎉

### 本日構築したもの

| Section | 内容 | Snowflake機能 |
|---------|------|--------------|
| 1. Data Exploration | データ理解・可視化 | Snowpark DataFrame |
| 2. Feature Engineering | 特徴量設計・作成 | Window関数 |
| 3. Single Store Model | 1店舗モデル学習 | XGBoost on Container Runtime |
| 4. **Distributed Training** | **20店舗を並列学習** | **ManyModelTraining / DPF** |
| 5. **Distributed Inference** | **全店舗を並列予測** | **ManyModelInference** |
| 6. Dashboard | 結果の可視化 | Streamlit in Snowflake |

### 分散学習のポイント
- `partition_by="STORE_ID"` でデータを自動分割
- 学習関数を定義するだけで、インフラ管理は不要
- モデルはSnowflakeステージに自動保存・自動ロード
- スケールアウトは `scale_cluster(N)` で簡単

### クリーンナップ
ハンズオン終了後、`setup/cleanup.sql` を実行してリソースを削除できます。"""),
], "06_dashboard_app.ipynb")

print("\n✅ 全6つのNotebookを作成しました！")
