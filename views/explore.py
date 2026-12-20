import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import core

core.page_header("데이터 탐색", "AI가 학습할 중고 오토바이 거래 데이터의 구조와 특징을 살펴보는 단계입니다.")
st.session_state["step_eda"] = True

df = core.get_used()
view = df.copy()
view["거래가"] = view["selling_price"].map(core.to_display)

c1, c2, c3, c4 = st.columns(4)
c1.metric("행 수", f"{len(df):,}")
c2.metric("브랜드 / 도시", f"{df['brand'].nunique()}개 / {df['city'].nunique()}곳")
c3.metric("중위 호가", core.money(df["selling_price"].median()))
c4.metric("경과 연수 범위", f"{df['age'].min()}~{df['age'].max()}년")
st.caption("원본 32,648행 중 완전히 같은 행(중복)을 제거하고, 25년 넘은 빈티지와 주행거리 20만km 초과 매물을 제외했습니다.")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["데이터 요약", "변수 정보", "시각화", "상관관계", "감가 인사이트"])

with tab1:
    n = st.slider("미리볼 행 수", 5, 100, 10)
    st.dataframe(df[["name", "brand", "engine_cc", "age", "km_driven", "owner", "city",
                     "selling_price"]].head(n), width="stretch")
    st.markdown("**수치형 변수 기술통계**")
    st.dataframe(df[["selling_price", "age", "km_driven", "engine_cc", "owner_n"]]
                 .describe().T.style.format("{:,.1f}"), width="stretch")
    st.download_button("정제된 데이터 CSV 다운로드", df.to_csv(index=False).encode("utf-8-sig"),
                       "bikefit_clean.csv", "text/csv")

with tab2:
    info = pd.DataFrame({
        "변수명": df.columns,
        "데이터 타입": [str(t) for t in df.dtypes],
        "결측치 수": df.isna().sum().values,
        "결측 비율(%)": (df.isna().mean() * 100).round(1).values,
        "고유값 수": df.nunique().values,
    })
    st.dataframe(info, width="stretch", hide_index=True)
    core.insight(
        "**파생 변수** · `family`: 브랜드 + 모델명 첫 단어로 만든 모델 계열(예: Bajaj Pulsar) · "
        "`owner_n`: 'First Owner' → 1 · `engine_cc`: 원본 power 열(배기량, cc)"
    )

with tab3:
    numeric = {"거래가": "거래가", "주행거리": "km_driven", "경과 연수": "age", "배기량": "engine_cc",
               "소유주 수": "owner_n"}
    cats = {"없음": None, "브랜드": "brand", "도시": "city", "소유주": "owner"}
    k1, k2, k3, k4 = st.columns(4)
    kind = k1.selectbox("그래프 유형", ["Histogram", "Box Plot", "Scatter Plot", "Bar Chart"])
    if kind == "Histogram":
        x = k2.selectbox("변수", list(numeric), index=0)
        bins = k3.slider("구간 수", 10, 100, 40)
        fig = px.histogram(view, x=numeric[x], nbins=bins, labels={numeric[x]: x})
    elif kind == "Box Plot":
        y = k2.selectbox("수치 변수", list(numeric), index=0)
        g = k3.selectbox("그룹", ["브랜드", "도시", "소유주"])
        data = view
        if g in ("브랜드", "도시"):
            top = view[cats[g]].value_counts().head(10).index
            data = view[view[cats[g]].isin(top)]
        fig = px.box(data, x=cats[g], y=numeric[y], labels={numeric[y]: y, cats[g]: g})
    elif kind == "Scatter Plot":
        x = k2.selectbox("X축", list(numeric), index=2)
        y = k3.selectbox("Y축", list(numeric), index=0)
        col = k4.selectbox("색 구분", list(cats), index=3)
        fig = px.scatter(view, x=numeric[x], y=numeric[y], color=cats[col], opacity=.6,
                         hover_name="name", labels={numeric[x]: x, numeric[y]: y})
        if numeric[y] == "거래가":
            fig.update_yaxes(type="log")
    else:
        g = k2.selectbox("범주", ["브랜드", "도시", "소유주"])
        agg = k3.selectbox("값", ["매물 수", "평균 거래가"])
        grp = view.groupby(cats[g]).agg(매물수=("name", "size"), 평균거래가=("거래가", "mean")).reset_index()
        col = "매물수" if agg == "매물 수" else "평균거래가"
        grp = grp.sort_values(col, ascending=False).head(15)
        fig = px.bar(grp, x=cats[g], y=col, labels={cats[g]: g})
    fig.update_layout(height=430, margin=dict(t=20, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption(f"금액 단위: {core.money_unit()}")

with tab4:
    method = st.radio("상관계수", ["pearson", "spearman", "kendall"], horizontal=True)
    cols = {"selling_price": "거래가", "km_driven": "주행거리",
            "age": "경과 연수", "engine_cc": "배기량", "owner_n": "소유주 수"}
    corr = df[list(cols)].rename(columns=cols).corr(method=method)
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
    fig.update_layout(height=470, margin=dict(t=20, b=10))
    st.plotly_chart(fig, width="stretch")
    top = corr["거래가"].drop("거래가").abs().sort_values(ascending=False)
    core.insight(f"거래가와 가장 관련이 큰 변수는 **{top.index[0]}**({corr.loc[top.index[0], '거래가']:+.2f}), "
               f"그다음은 **{top.index[1]}**({corr.loc[top.index[1], '거래가']:+.2f})입니다.")

with tab5:
    st.markdown("**출고 후 시간이 지날수록 가격이 얼마나 떨어지나? (브랜드별 감가 곡선)**")
    st.caption("같은 모델 계열 안에서 비교하기 위해, 각 매물 가격을 '해당 모델 계열의 출고 1~3년 차 중위 가격' 대비 %로 바꿨습니다.")
    d = df.copy()
    base = d[d["age"] <= 3].groupby("family")["selling_price"].median()
    d = d[d["family"].isin(base[base.notna()].index)]
    d["잔존가치율"] = d["selling_price"] / d["family"].map(base) * 100
    d = d[(d["잔존가치율"] > 5) & (d["잔존가치율"] < 200)]
    d["경과 연수"] = d["age"].clip(upper=12)
    top_b = d["brand"].value_counts().head(6).index
    line = (d[d["brand"].isin(top_b)].groupby(["brand", "경과 연수"])["잔존가치율"]
            .median().reset_index())
    line = line[line.groupby("brand")["경과 연수"].transform("count") >= 4]
    fig = px.line(line, x="경과 연수", y="잔존가치율", color="brand", markers=True,
                  labels={"잔존가치율": "잔존가치율(%)", "brand": "브랜드"})
    fig.update_layout(height=420, margin=dict(t=20, b=10))
    st.plotly_chart(fig, width="stretch")

    keep = d[d["age"].between(6, 9)].groupby("brand").filter(lambda g: len(g) >= 20)
    if not keep.empty:
        rank = keep.groupby("brand")["잔존가치율"].median().sort_values(ascending=False)
        core.insight(f"출고 6~9년 차 기준 **가치가 가장 잘 유지되는 브랜드는 {rank.index[0]}**"
                f"(1~3년 차 시세의 약 {rank.iloc[0]:.0f}%), 가장 많이 떨어지는 브랜드는 **{rank.index[-1]}**"
                f"(약 {rank.iloc[-1]:.0f}%)입니다.")
    per_year = np.expm1(np.polyfit(d["age"], np.log(d["잔존가치율"]), 1)[0]) * 100
    st.caption(f"전체 평균으로 보면 1년마다 가치가 약 {abs(per_year):.1f}%씩 줄어듭니다 (로그 선형 추세).")

    st.markdown("**도시별 중위 호가 (매물 100건 이상 도시)**")
    cg = df.groupby("city").agg(매물=("name", "size"), 중위호가=("selling_price", "median"))
    cg = cg[cg["매물"] >= 100].sort_values("중위호가")
    fig = px.bar(cg.reset_index(), x=core.to_display(cg["중위호가"].values), y="city", orientation="h",
                 color_discrete_sequence=["#1F4E8C"], labels={"x": f"중위 호가 ({core.money_unit()})", "city": ""})
    fig.update_layout(height=380, margin=dict(t=10, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption("도시마다 매물 구성(브랜드·배기량)이 달라서 생기는 차이도 섞여 있습니다. 같은 조건 비교는 적정가 판별의 '도시별 시세' 탭에서 볼 수 있습니다.")
