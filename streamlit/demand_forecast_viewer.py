import streamlit as st
from snowflake.snowpark.context import get_active_session
from snowflake.snowpark import functions as F
import pandas as pd
import altair as alt

st.set_page_config(page_title="需要予測ダッシュボード", layout="wide")
st.title("📊 需要予測ダッシュボード")
st.caption("ManyModelTraining で学習した店舗別モデルの予測結果")

session = get_active_session()

tab1, tab2, tab3 = st.tabs(["📋 全店舗サマリー", "🔍 店舗別詳細", "🗺️ 地域別分析"])

with tab1:
    st.subheader("全店舗の予測精度")

    metrics = session.table("PREDICTIONS.MODEL_METRICS").to_pandas()

    col1, col2, col3 = st.columns(3)
    col1.metric("平均 RMSE", f"{metrics['TEST_RMSE'].mean():.2f}")
    col2.metric("平均 MAPE", f"{metrics['TEST_MAPE'].mean():.1f}%")
    col3.metric("モデル数", f"{len(metrics)}")

    chart = alt.Chart(metrics).mark_bar().encode(
        x=alt.X("STORE_ID:N", sort="-y", title="店舗"),
        y=alt.Y("TEST_RMSE:Q", title="RMSE"),
        color=alt.condition(
            alt.datum.TEST_RMSE > metrics["TEST_RMSE"].mean(),
            alt.value("coral"),
            alt.value("steelblue")
        ),
        tooltip=["STORE_ID", "TEST_RMSE", "TEST_MAE", "TEST_MAPE"]
    ).properties(height=400, title="店舗別 RMSE（赤=平均以上）")
    st.altair_chart(chart, use_container_width=True)

    st.dataframe(metrics.sort_values("TEST_RMSE"), use_container_width=True)

with tab2:
    st.subheader("店舗別 予測 vs 実績")

    predictions = session.table("PREDICTIONS.STORE_PREDICTIONS")
    store_ids = sorted([r[0] for r in predictions.select("STORE_ID").distinct().collect()])
    selected_store = st.selectbox("店舗を選択", store_ids)

    store_pred = predictions.filter(
        F.col("STORE_ID") == selected_store
    ).sort("SALE_DATE").to_pandas()

    line_data = pd.melt(
        store_pred[["SALE_DATE", "DAILY_SALES_AMOUNT", "PREDICTED_SALES"]],
        id_vars=["SALE_DATE"],
        value_vars=["DAILY_SALES_AMOUNT", "PREDICTED_SALES"],
        var_name="TYPE", value_name="SALES"
    )
    line_data["TYPE"] = line_data["TYPE"].map({
        "DAILY_SALES_AMOUNT": "実績", "PREDICTED_SALES": "予測"
    })

    line_chart = alt.Chart(line_data).mark_line(opacity=0.8).encode(
        x=alt.X("SALE_DATE:T", title="日付"),
        y=alt.Y("SALES:Q", title="売上"),
        color=alt.Color("TYPE:N", title=""),
        tooltip=["SALE_DATE:T", "TYPE:N", "SALES:Q"]
    ).properties(height=400, title=f"{selected_store} - 予測 vs 実績")
    st.altair_chart(line_chart, use_container_width=True)

    error_chart = alt.Chart(store_pred).mark_bar().encode(
        x=alt.X("PREDICTION_ERROR:Q", bin=alt.Bin(maxbins=30), title="予測誤差"),
        y=alt.Y("count()", title="頻度")
    ).properties(height=300, title="予測誤差の分布")
    st.altair_chart(error_chart, use_container_width=True)

with tab3:
    st.subheader("地域別の予測精度")

    stores = session.table("RAW_DATA.STORES").to_pandas()
    merged = metrics.merge(stores[["STORE_ID", "REGION", "STORE_TYPE"]], on="STORE_ID")

    region_stats = merged.groupby("REGION").agg(
        AVG_RMSE=("TEST_RMSE", "mean"),
        AVG_MAPE=("TEST_MAPE", "mean"),
        STORE_COUNT=("STORE_ID", "count")
    ).reset_index().round(2)

    region_chart = alt.Chart(region_stats).mark_bar().encode(
        x=alt.X("REGION:N", title="地域"),
        y=alt.Y("AVG_MAPE:Q", title="平均 MAPE (%)"),
        color="REGION:N",
        tooltip=["REGION", "AVG_RMSE", "AVG_MAPE", "STORE_COUNT"]
    ).properties(height=400, title="地域別 平均MAPE")
    st.altair_chart(region_chart, use_container_width=True)

    type_stats = merged.groupby("STORE_TYPE").agg(
        AVG_RMSE=("TEST_RMSE", "mean"),
        AVG_MAPE=("TEST_MAPE", "mean"),
        STORE_COUNT=("STORE_ID", "count")
    ).reset_index().round(2)
    st.dataframe(type_stats, use_container_width=True)
