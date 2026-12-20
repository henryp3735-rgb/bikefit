import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import core

core.page_header("저평가 매물 레이더", "전체 매물을 AI 시세와 비교해 시세보다 싸게 나온 매물을 찾아냅니다. 딜러의 매입 판단과 중고 플랫폼의 추천 배지에 활용할 수 있습니다.")

df = core.get_used()
bundle = core.get_model_bundle()
d = df.copy()
d["ai_price"] = bundle["oof"]
d["gap"] = (d["ai_price"] - d["selling_price"]) / d["ai_price"] * 100  # +면 시세보다 쌈


def label(g):
    if g >= 15:
        return "🟢 저평가"
    if g <= -15:
        return "🔴 고평가"
    return "🔵 시세 수준"


d["판정"] = d["gap"].map(label)

with st.container(border=True):
    f1, f2, f3, f4 = st.columns(4)
    brands = f1.multiselect("브랜드", sorted(d["brand"].unique()), placeholder="전체")
    city_sel = f1.multiselect("도시", d["city"].value_counts().head(25).index.tolist(), placeholder="전체")
    max_age = f2.slider("최대 경과 연수", 1, int(d["age"].max()), 10)
    max_km = f3.slider("최대 주행거리 (km)", 5000, 100000, 60000, 5000)
    min_gap = f4.slider("최소 할인율 (%)", 0, 40, 15)
    price_max = d["selling_price"].quantile(0.99)
    budget = st.slider(f"최대 가격 ({core.money_unit()})", 0.0, float(core.to_display(price_max)),
                       float(core.to_display(price_max)), step=float(round(core.to_display(price_max) / 100, -2) or 1),
                       format="%d")

f = d[(d["age"] <= max_age) & (d["km_driven"] <= max_km) & (d["selling_price"] <= core.from_display(budget))]
if brands:
    f = f[f["brand"].isin(brands)]
if city_sel:
    f = f[f["city"].isin(city_sel)]
hits = f[f["gap"] >= min_gap].sort_values("gap", ascending=False)

k1, k2, k3, k4 = st.columns(4)
k1.metric("조건에 맞는 매물", f"{len(f):,}건")
k2.metric("저평가 매물", f"{len(hits):,}건", help=f"AI 시세보다 {min_gap}% 이상 싸게 나온 매물")
k3.metric("평균 할인율", f"{hits['gap'].mean():.0f}%" if len(hits) else "-")
k4.metric("총 절약 가능액", core.money((hits["ai_price"] - hits["selling_price"]).sum()) if len(hits) else "-")

l, r = st.columns([1.3, 1])
with l:
    fig = px.scatter(
        f.assign(실제가=core.to_display(f["selling_price"]), AI시세=core.to_display(f["ai_price"])),
        x="AI시세", y="실제가", color="판정", hover_name="name",
        hover_data={"age": True, "city": True, "km_driven": ":,", "gap": ":.0f"},
        color_discrete_map={"🟢 저평가": "#2f9e66", "🔵 시세 수준": "#93b4f5", "🔴 고평가": "#e05555"},
        log_x=True, log_y=True, opacity=.75)
    lim = [f["ai_price"].min(), f["ai_price"].max()] if len(f) else [1, 2]
    fig.add_scatter(x=core.to_display(np.array(lim)), y=core.to_display(np.array(lim)), mode="lines",
                    line=dict(dash="dash", color="#9aa4b8"), name="AI 시세선", showlegend=False)
    fig.update_layout(height=430, margin=dict(t=10, b=10), legend_title=None,
                      xaxis_title=f"AI 시세 ({core.money_unit()})", yaxis_title=f"실제 매물가 ({core.money_unit()})")
    st.plotly_chart(fig, width="stretch")
    st.caption("점선 아래에 있을수록 AI 시세보다 싸게 나온 매물입니다. AI 시세는 5겹 교차검증으로, 각 매물을 학습에 쓰지 않은 모델이 예측한 값입니다.")
with r:
    by_brand = f.groupby("brand").agg(매물=("name", "size"), 저평가비율=("gap", lambda g: (g >= min_gap).mean() * 100))
    by_brand = by_brand[by_brand["매물"] >= 5].sort_values("저평가비율", ascending=True).tail(10)
    fig = px.bar(by_brand.reset_index(), x="저평가비율", y="brand", orientation="h",
                 color_discrete_sequence=["#2563eb"], labels={"저평가비율": "저평가 매물 비율(%)", "brand": ""})
    fig.update_layout(height=430, margin=dict(t=10, b=10))
    st.plotly_chart(fig, width="stretch")

st.markdown("#### 🎯 추천 매물 리스트")
if hits.empty:
    st.info("조건에 맞는 저평가 매물이 없습니다. 할인율이나 필터를 조정해 보세요.")
else:
    table = pd.DataFrame({
        "모델": hits["name"], "경과 연수": hits["age"], "주행거리(km)": hits["km_driven"].map("{:,.0f}".format),
        "소유주": hits["owner_n"].astype(int).astype(str) + "번째", "도시": hits["city"],
        "매물가": hits["selling_price"].map(core.money), "AI 시세": hits["ai_price"].map(core.money),
        "할인율": hits["gap"].map("{:.0f}%".format),
    })
    st.dataframe(table.head(30), width="stretch", hide_index=True)
    st.download_button("저평가 매물 CSV 다운로드", table.to_csv(index=False).encode("utf-8-sig"),
                       "bikefit_deals.csv", "text/csv")
    pick = st.selectbox("자세히 판별할 매물", hits["name"].head(30).unique())
    if st.button("이 모델 적정가 판별하기 →", type="primary"):
        st.session_state["prefill_model"] = pick
        st.switch_page("views/price_check.py")

st.caption("⚠️ 데이터에 없는 사고 이력, 정비 상태, 튜닝 여부 때문에 싸게 나온 매물일 수 있습니다. 실제 거래 전 반드시 점검하세요.")
