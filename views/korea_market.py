import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import core

core.page_header(
    "국내 시장 인사이트",
    "국토교통부 이륜자동차정보(서울·경기 제외 전국, 2013년 이후 신고분 131만 대)로 국내 라이더가 실제로 타는 브랜드·모델과 "
    "이륜차가 얼마나 오래 쓰이는지 분석합니다. 해외 데이터로 만든 AI를 국내 시장에 맞게 보완하는 근거 자료입니다.",
)

b = core.get_kr()
cut_m = core.kr_cutoff_m(b)
cut_year = cut_m // 12
act = b[b["active"]]
st.session_state["step_korea"] = True

c1, c2, c3, c4 = st.columns(4)
c1.metric("누적 등록 (2013~)", f"{len(b):,}대")
c2.metric("현재 운행 중", f"{len(act):,}대", help="폐지(용도폐지·도난·분실 등) 기록이 없는 차량")
c3.metric("운행 중 전기 이륜차", f"{(act['fuel'] == '전기').mean()*100:.1f}%")
c4.metric("운행 중 대형(260cc 초과)", f"{(act['size_class'] == '대형').mean()*100:.1f}%")
st.caption(f"데이터 기준 {core.m_to_str(cut_m)} · 서울·경기는 원본 파일에 포함되지 않음 · 차급은 자동차관리법 기준(경형 50cc 미만, 소형 100cc 이하, 중형 260cc 이하, 대형 260cc 초과) · "
           "제작자명이 일부 가려진 원본이라 시가표준액의 제작사명으로 브랜드를 복원했습니다.")

tab1, tab2, tab3, tab4 = st.tabs(["인기 브랜드와 모델", "연도별 추이", "지역별 현황", "얼마나 오래 탈까"])

with tab1:
    l, r = st.columns(2)
    with l:
        bs = act[act["brand"] != "기타"]["brand"].value_counts().head(12)
        share = bs / len(act) * 100
        fig = px.bar(x=share.values[::-1], y=share.index[::-1], orientation="h", text=[f"{v:.1f}%" for v in share.values[::-1]],
                     color_discrete_sequence=["#1F4E8C"], labels={"x": "운행 중 점유율(%)", "y": ""})
        fig.update_layout(height=440, margin=dict(t=30, b=10), title="브랜드 점유율 (운행 중)")
        st.plotly_chart(fig, width="stretch")
    with r:
        ms = (act.assign(label=act["brand"].astype(str) + " " + act["model"].astype(str))["label"].value_counts().head(12))
        fig = px.bar(x=ms.values[::-1], y=ms.index[::-1], orientation="h", text=[f"{v:,}" for v in ms.values[::-1]],
                     color_discrete_sequence=["#9DB4D6"], labels={"x": "운행 대수", "y": ""})
        fig.update_layout(height=440, margin=dict(t=30, b=10), title="인기 모델 TOP 12 (운행 중)")
        st.plotly_chart(fig, width="stretch")
    top_b = bs.index[0]
    core.insight(f"국내(서울·경기 제외)에서 운행 중인 이륜차의 **{share.iloc[0]:.0f}%가 {top_b}**이고, 상위 3개 브랜드가 {share.iloc[:3].sum():.0f}%를 차지합니다. "
            f"가장 많은 모델은 **{ms.index[0]}**({ms.iloc[0]:,}대)입니다. 이 점유율은 '라이더 성향 진단' 추천에 국내 인기 가산점으로 반영됩니다.")
    st.caption("모델 코드가 시판명으로 확인된 것(예: WW125 → PCX 125)만 이름을 바꿨고, 나머지는 원본 차량명 그대로 표시합니다.")

    cls = act["size_class"].value_counts().reindex(["경형", "소형", "중형", "대형"]).fillna(0)
    fig = px.pie(values=cls.values, names=list(cls.index), hole=.55, color=list(cls.index),
                 color_discrete_map={"경형": "#D5DEEA", "소형": "#9DB4D6", "중형": "#1F4E8C", "대형": "#16202C"})
    fig.update_layout(height=320, margin=dict(t=30, b=10), title="차급 구성 (운행 중)")
    st.plotly_chart(fig, width="stretch")

with tab2:
    yr = b[b["reg_year"] < cut_year].groupby("reg_year").agg(
        신규등록=("brand", "size"), 전기=("fuel", lambda s: (s == "전기").mean() * 100),
        대형=("size_class", lambda s: (s == "대형").mean() * 100)).reset_index()
    fig = go.Figure()
    fig.add_bar(x=yr["reg_year"], y=yr["신규등록"], name="신규 등록 대수", marker_color="#D5DEEA")
    fig.add_scatter(x=yr["reg_year"], y=yr["전기"], name="전기 비중(%)", yaxis="y2", mode="lines+markers", line=dict(color="#2E8B57", width=3))
    fig.add_scatter(x=yr["reg_year"], y=yr["대형"], name="대형 비중(%)", yaxis="y2", mode="lines+markers", line=dict(color="#1F4E8C", width=3))
    fig.update_layout(height=430, margin=dict(t=20, b=10), xaxis_title="최초 등록 연도",
                      yaxis=dict(title="신규 등록 대수"), yaxis2=dict(title="비중(%)", overlaying="y", side="right",
                                  range=[0, max(yr["대형"].max(), yr["전기"].max()) * 1.2], showgrid=False),
                      legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, width="stretch")
    peak = yr.loc[yr["신규등록"].idxmax()]
    last = yr.iloc[-1]
    core.insight(f"신규 등록은 **{int(peak['reg_year'])}년**에 {int(peak['신규등록']):,}대로 가장 많았고, {int(last['reg_year'])}년에는 "
            f"{int(last['신규등록']):,}대였습니다. 그 사이 대형 비중은 {yr['대형'].iloc[0]:.0f}% → {last['대형']:.0f}%로 바뀌었습니다.")

    top5 = act[act["brand"] != "기타"]["brand"].value_counts().head(6).index
    yb = b[(b["reg_year"] < cut_year) & b["brand"].isin(top5)]
    sh = (yb.groupby(["reg_year", yb["brand"].astype(str)]).size()
          / b[b["reg_year"] < cut_year].groupby("reg_year").size() * 100).reset_index(name="점유율")
    sh.columns = ["reg_year", "brand", "점유율"]
    fig = px.line(sh, x="reg_year", y="점유율", color="brand", markers=True,
                  labels={"reg_year": "최초 등록 연도", "점유율": "신규 등록 점유율(%)", "brand": "브랜드"})
    fig.update_layout(height=380, margin=dict(t=20, b=10))
    st.plotly_chart(fig, width="stretch")

with tab3:
    g = b.groupby("sido", observed=True).agg(운행중=("active", "sum"), 누적=("active", "size"),
                                             대형비중=("size_class", lambda s: (s == "대형").mean() * 100),
                                             전기비중=("fuel", lambda s: (s == "전기").mean() * 100)).reset_index()
    g["sido"] = g["sido"].astype(str)
    g = g.sort_values("운행중")
    l, r = st.columns([1.2, 1])
    with l:
        fig = px.bar(g, x="운행중", y="sido", orientation="h", color="대형비중", color_continuous_scale="Blues",
                     labels={"운행중": "운행 중 대수", "sido": "", "대형비중": "대형 비중(%)"})
        fig.update_layout(height=480, margin=dict(t=10, b=10))
        st.plotly_chart(fig, width="stretch")
    with r:
        gsel = st.selectbox("지역 선택", g["sido"].tolist()[::-1])
        gb = act[(act["sido"] == gsel) & (act["brand"] != "기타")]["brand"].astype(str).value_counts(normalize=True).head(6) * 100
        fig = px.bar(x=gb.index, y=gb.values, text=[f"{v:.0f}%" for v in gb.values], color_discrete_sequence=["#1F4E8C"],
                     labels={"x": "", "y": "점유율(%)"})
        fig.update_layout(height=360, margin=dict(t=30, b=10), title=f"{gsel} 인기 브랜드")
        st.plotly_chart(fig, width="stretch")
    st.caption("색이 진할수록 대형(260cc 초과) 바이크 비중이 높은 지역입니다. 딜러 입점·시승 행사 지역을 고를 때 참고할 수 있습니다.")

with tab4:
    st.markdown("**등록 후 몇 년이나 계속 쓰일까? (카플란-마이어 생존 분석)**")
    st.caption("아직 폐지되지 않은 차량은 '지금까지 쓰이고 있음'으로 반영하는 생존 분석 방법으로, 등록 후 시간에 따라 등록이 유지될 확률을 추정했습니다. "
               "폐지에는 폐차뿐 아니라 사용 중단 신고도 포함됩니다.")
    dur = ((b["dereg_m"].fillna(cut_m) - b["reg_m"]).astype(float) / 12).clip(lower=0).values
    ev = (~b["active"]).astype(int).values
    grid = np.linspace(0, 10, 41)
    by = st.radio("비교 기준", ["차급", "브랜드"], horizontal=True)
    if by == "차급":
        groups = ["경형", "소형", "중형", "대형"]
        key = b["size_class"].astype(str).values
    else:
        groups = act[act["brand"] != "기타"]["brand"].value_counts().head(6).index.tolist()
        key = b["brand"].astype(str).values
    fig = go.Figure()
    rows = []
    for gname in groups:
        m = key == gname
        if m.sum() < 200:
            continue
        sv = core.km_survival(dur[m], ev[m], grid)
        fig.add_scatter(x=grid, y=sv * 100, mode="lines", name=gname, line=dict(width=3))
        med = grid[np.argmax(sv <= 0.5)] if (sv <= 0.5).any() else np.nan
        rows.append({"구분": gname, "대수": int(m.sum()), "3년 유지율(%)": sv[12] * 100, "5년 유지율(%)": sv[20] * 100,
                     "절반이 폐지되는 시점": f"약 {med:.1f}년" if pd.notna(med) else "10년 이상"})
    fig.update_layout(height=420, margin=dict(t=10, b=10), xaxis_title="등록 후 경과 연수", yaxis_title="등록 유지 확률(%)",
                      yaxis_range=[0, 100])
    st.plotly_chart(fig, width="stretch")
    tbl = pd.DataFrame(rows)
    st.dataframe(tbl.style.format({"대수": "{:,}", "3년 유지율(%)": "{:.0f}", "5년 유지율(%)": "{:.0f}"}),
                 width="stretch", hide_index=True)
    if len(tbl) >= 2:
        best, worst = tbl.loc[tbl["5년 유지율(%)"].idxmax()], tbl.loc[tbl["5년 유지율(%)"].idxmin()]
        core.insight(f"등록 5년 뒤에도 계속 쓰이는 비율은 **{best['구분']}**이 {best['5년 유지율(%)']:.0f}%로 가장 높고, "
                f"**{worst['구분']}**은 {worst['5년 유지율(%)']:.0f}%로 가장 낮습니다. "
                "구분에 따라 등록이 유지되는 기간이 크게 다르므로, 중고 거래 플랫폼은 이 차이를 매물 신뢰도나 보증 상품 설계에 활용할 수 있습니다. "
                "폐지 사유에는 폐차 외에 사용 중단 신고도 섞여 있어 실제 수명과는 다를 수 있습니다.")

st.markdown("##### 이 데이터가 BikeFit에 쓰이는 곳")
st.markdown(
    "- **국내 적정가 판별:** 모델 목록과 '이 모델 국내 현황'(등록 대수, 지역, 연식 분포)에 쓰입니다.\n"
    "- **라이더 성향 진단:** 추천 점수에 국내 운행 점유율을 국내 인기도(10%)로 반영하고, 추천 카드에 점유율을 표시합니다.\n"
    "- **비즈니스 근거:** 지역별 대형 바이크 비중, 브랜드별 사용 기간은 딜러 입점 지역 선정과 매입 우선순위 판단에 쓸 수 있습니다.\n"
    f"- 출처: [공공데이터포털 · 국토교통부_이륜자동차정보 서울경기 외]({core.KR_REG_SOURCE}) (이용허락범위 제한 없음). 등록번호 등 개별 차량을 특정하는 정보는 쓰지 않았습니다."
)
