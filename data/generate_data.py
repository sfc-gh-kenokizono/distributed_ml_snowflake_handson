import pandas as pd
import numpy as np
from datetime import date, timedelta

np.random.seed(42)

STORES = [
    {"STORE_ID": f"STORE_{i:03d}", "STORE_NAME": name, "REGION": region, "STORE_TYPE": stype}
    for i, (name, region, stype) in enumerate([
        ("渋谷店", "関東", "旗艦店"), ("新宿店", "関東", "旗艦店"), ("池袋店", "関東", "標準店"),
        ("横浜店", "関東", "標準店"), ("大宮店", "関東", "小型店"), ("千葉店", "関東", "小型店"),
        ("梅田店", "関西", "旗艦店"), ("心斎橋店", "関西", "旗艦店"), ("京都店", "関西", "標準店"),
        ("神戸店", "関西", "標準店"), ("奈良店", "関西", "小型店"),
        ("名古屋店", "中部", "旗艦店"), ("静岡店", "中部", "標準店"), ("金沢店", "中部", "小型店"),
        ("札幌店", "北海道", "旗艦店"), ("旭川店", "北海道", "小型店"),
        ("博多店", "九州", "旗艦店"), ("熊本店", "九州", "標準店"), ("鹿児島店", "九州", "小型店"),
        ("仙台店", "東北", "標準店"),
    ], 1)
]

stores_df = pd.DataFrame(STORES)
stores_df.to_csv("/Users/kenokizono/Code/distributed_ml_snowflake_handson/data/stores.csv", index=False)
print(f"stores.csv: {len(stores_df)} rows")

start_date = date(2023, 1, 1)
end_date = date(2024, 12, 31)
dates = pd.date_range(start_date, end_date, freq="D")

rows = []
for store in STORES:
    sid = store["STORE_ID"]
    stype = store["STORE_TYPE"]

    base_sales = {"旗艦店": 800, "標準店": 500, "小型店": 300}[stype]
    base_items = {"旗艦店": 120, "標準店": 80, "小型店": 50}[stype]

    for d in dates:
        dow = d.dayofweek
        month = d.month

        seasonal = 1.0
        if month in [3, 4]:
            seasonal = 1.15
        elif month in [7, 8]:
            seasonal = 0.90
        elif month == 12:
            seasonal = 1.40
        elif month == 1:
            seasonal = 1.20

        weekend = 1.3 if dow >= 5 else 1.0
        trend = 1.0 + (d - dates[0]).days * 0.0001

        noise = np.random.normal(1.0, 0.15)
        daily_sales = max(50, base_sales * seasonal * weekend * trend * noise)
        daily_items = max(10, int(base_items * seasonal * weekend * trend * np.random.normal(1.0, 0.12)))

        rows.append({
            "STORE_ID": sid,
            "SALE_DATE": d.strftime("%Y-%m-%d"),
            "DAILY_SALES_AMOUNT": round(daily_sales, 2),
            "DAILY_ITEM_COUNT": daily_items,
            "IS_HOLIDAY": int(dow >= 5 or (month == 1 and d.day <= 3) or (month == 12 and d.day >= 29)),
            "TEMPERATURE": round(np.random.normal(
                {1:5,2:6,3:10,4:15,5:20,6:24,7:28,8:30,9:25,10:18,11:12,12:7}[month], 3), 1),
            "IS_RAINY": int(np.random.random() < 0.3),
        })

sales_df = pd.DataFrame(rows)
sales_df.to_csv("/Users/kenokizono/Code/distributed_ml_snowflake_handson/data/daily_sales.csv", index=False)
print(f"daily_sales.csv: {len(sales_df)} rows")
