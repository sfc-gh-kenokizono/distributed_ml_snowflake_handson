# Snowflake 分散機械学習 Hands-on Lab
## 店舗別需要予測 × ManyModelTraining

[![Snowflake](https://img.shields.io/badge/Snowflake-29B5E8?logo=snowflake&logoColor=white)](https://www.snowflake.com/)
[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-FF6600?logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)

## 📌 概要

このハンズオンでは、架空の小売チェーン「Snow Mart」の日次売上データを使用し、
**各店舗ごとの需要予測モデル**を構築しながら、Snowflakeの**分散機械学習**機能を体験します。

**ManyModelTraining（DPF: Distributed Partition Function）** を使うことで、
20店舗分のモデルを **並列で一気に学習・推論** する方法を学びます。

## 🎯 ハンズオンの目的

- **分散機械学習** の概念と実践的な使い方を理解する
- **ManyModelTraining** で複数モデルを並列学習する
- **ManyModelInference** で並列推論を実行する
- 単一モデル vs 分散学習の違いを体感する
- **Streamlit** で予測結果をインタラクティブに可視化する

## 📊 使用データ

| テーブル | 説明 | レコード数 |
|---------|------|-----------|
| STORES | 店舗マスタ（20店舗） | 20 |
| DAILY_SALES | 日次売上（2023/1〜2024/12） | 14,620 |

### 店舗構成
- **6地域**: 関東、関西、中部、北海道、九州、東北
- **3タイプ**: 旗艦店、標準店、小型店

## 🎭 シナリオ

> あなたは小売チェーン「Snow Mart」のデータサイエンティストです。
>
> **2024年前半**までのデータで各店舗のモデルを学習し、
> **2024年後半**の日次売上を予測したいと考えています。

## 📁 ハンズオン構成

```
distributed_ml_snowflake_handson/
├── setup/
│   ├── setup.sql                          # 環境セットアップ
│   └── cleanup.sql                        # クリーンナップ
├── notebooks/
│   ├── 01_data_exploration.ipynb          # データ探索
│   ├── 02_feature_engineering.ipynb       # 特徴量エンジニアリング
│   ├── 03_single_store_model.ipynb        # 単一店舗モデル（比較用）
│   ├── 04_distributed_training.ipynb      # 🚀 分散学習（メイン）
│   ├── 05_distributed_inference.ipynb     # 🚀 分散推論
│   ├── 06_dashboard_app.ipynb             # Streamlitアプリ作成
│   └── environment.yml                    # パッケージ依存関係
├── streamlit/
│   └── demand_forecast_viewer.py          # ダッシュボードアプリ
├── data/
│   ├── stores.csv                         # 店舗マスタ
│   └── daily_sales.csv                    # 日次売上
└── _internal/
    └── instructor_guide.md                # 講師用ガイド
```

## 🔄 ワークフロー

```mermaid
flowchart LR
    A[(Data)] --> B[Feature Engineering] --> C[Single Store Model]
    B --> D[🚀 Distributed Training]
    D --> E[🚀 Distributed Inference]
    E --> F[Dashboard]
```

| Section | 内容 | Snowflake機能 |
|---------|------|--------------|
| **1. Data Exploration** | データ理解・可視化 | Snowpark DataFrame |
| **2. Feature Engineering** | ラグ・ローリング・カレンダー特徴量 | Window関数 |
| **3. Single Store Model** | 1店舗でXGBoost学習（比較用） | Container Runtime |
| **4. Distributed Training** | 🚀 20店舗を並列学習 | **ManyModelTraining / DPF** |
| **5. Distributed Inference** | 🚀 全店舗を並列予測 | **ManyModelInference** |
| **6. Dashboard** | Streamlitで結果可視化 | Streamlit in Snowflake |

## ⏱️ 所要時間

| セクション | 時間 |
|-----------|------|
| 事前準備（setup.sql） | 5分 |
| Section 1: データ探索 | 10分 |
| Section 2: 特徴量エンジニアリング | 15分 |
| Section 3: 単一店舗モデル | 10分 |
| Section 4: 分散学習 | 20分 |
| Section 5: 分散推論 | 15分 |
| Section 6: ダッシュボード | 10分 |
| **合計** | **約85分** |

## 🚀 クイックスタート

### 1. 環境構築

```sql
-- setup/setup.sql を Snowsight で実行
```

### 2. ハンズオン実行

Snowflake Notebookを順番に実行:

1. `01_DATA_EXPLORATION` — データ理解
2. `02_FEATURE_ENGINEERING` — 特徴量作成
3. `03_SINGLE_STORE_MODEL` — 1店舗で学習（比較用）
4. `04_DISTRIBUTED_TRAINING` — 🚀 **20店舗を並列学習**
5. `05_DISTRIBUTED_INFERENCE` — 🚀 **全店舗を並列予測**
6. `06_DASHBOARD_APP` — Streamlitアプリで可視化

## 📋 前提条件

- Snowflakeアカウント（トライアルアカウント可）
- ACCOUNTADMIN または必要な権限
- コンテナランタイム対応リージョン

## 🔑 学習できるスキル

| スキル | 説明 |
|-------|------|
| **ManyModelTraining** | データをパーティション分割して並列モデル学習 |
| **ManyModelInference** | 学習済みモデルで並列推論 |
| **DPF** | Distributed Partition Functionの仕組み |
| **時系列特徴量** | ラグ、ローリング統計量、カレンダー特徴量 |
| **XGBoost** | 勾配ブースティングによる需要予測 |

## 🔗 参考リンク

- [ManyModelTraining ドキュメント](https://docs.snowflake.com/en/developer-guide/snowflake-ml/train-models-across-partitions)
- [DPF ドキュメント](https://docs.snowflake.com/en/developer-guide/snowflake-ml/process-data-across-partitions)
- [Snowflake ML Overview](https://docs.snowflake.com/en/developer-guide/snowflake-ml/overview)
- [Streamlit in Snowflake](https://docs.snowflake.com/en/developer-guide/streamlit/about-streamlit)
