import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import core

core.page_header(
    "국내 적정가 판별",
    "국내에 등록된 모델을 고르면, 정부 시가표준액의 기준가격을 출발점으로 AI가 연식·주행거리·소유주 수에 따른 시장 가치를 추정합니다.",
)

cat = core.kr_models()
kr = core.get_kr()
used = core.get_used()
h = core.fit_hedonic(used)
cut_m = core.kr_cutoff_m(kr)

# ------------------------------------------------------------------ 입력
brand_order = cat.groupby("brand")["registrations"].sum().sort_values(ascending=False).index.tolist()
pre = st.session_state.pop("prefill_kr", None)

left, right = st.columns([1, 1.55], gap="large")
with left:
    st.markdown("##### 1. 매물 정보 입력")
    brand = st.selectbox("브랜드", brand_order, index=brand_order.index(pre[0]) if pre and pre[0] in brand_order else 0,
                         help="국내 등록 대수가 많은 순서입니다.")
    sub = cat[cat["brand"] == brand].sort_values("registrations", ascending=False)
    models = sub["model"].tolist()
    m_idx = models.index(pre[1]) if pre and pre[1] in models else 0
    model = st.selectbox("모델", models, index=m_idx,
                         format_func=lambda m: f"{m}  (국내 등록 {int(sub.loc[sub['model'] == m, 'registrations'].iloc[0]):,}대)")
    row = sub[sub["model"] == model].iloc[0]
    base = float(row["base_price"])
    cc = float(row["cc"])
    cc_txt = f"약 **{cc:,.0f}cc**" if row.get("cc_known", True) else "**260cc 초과**"
    st.caption(f"차급 **{row['size_class']}** · 배기량 {cc_txt} · 시가표준액 기준가격 **{core.won(base)}**")

    y_lo = int(max(row["model_year_min"], core.KR_REF_YEAR - 15)) if pd.notna(row["model_year_min"]) else core.KR_REF_YEAR - 10
    y_lo = min(y_lo, core.KR_REF_YEAR - 1)
    model_year = st.slider("모델 연도", y_lo, core.KR_REF_YEAR, max(y_lo, core.KR_REF_YEAR - 3))
    age = core.KR_REF_YEAR - model_year
    km = st.number_input("주행거리 (km)", 0, 200000, int(h["kmy"] * max(age, 1) // 500 * 500), 500)
    owner = st.selectbox("소유주 수", [1, 2, 3, 4], format_func=lambda x: f"{x}번째 주인" if x < 4 else "4번째 이상")
    asking = st.number_input("판매자가 부른 가격 (원, 0이면 생략)", 0, 100_000_000, 0, 100_000)
    with st.expander("가정값 조정"):
        anchor = st.slider("출고 2년 차 시장 잔존율", 0.70, 0.95, core.MARKET_ANCHOR_2Y, 0.01,
                           help="신차 기준가격 대비 2년 차 시세 비율. 기본값 0.88은 인도 두 데이터셋(신차가 대비 0.94, 0.82)의 평균입니다.")
    go_btn = st.button("국내 적정가 판별하기", type="primary", width="stretch")

if go_btn:
    kmy = h["kmy"]
    r, rl, rh = core.market_ratio(h, age, km, owner, anchor)
    r_next = core.market_ratio(h, age + 1, km + kmy, owner, anchor)[0]
    ages = np.arange(0, 13)
    curve = np.array([core.market_ratio(h, a, kmy * max(a, 0.5), 1, anchor) for a in ages])

    m = kr[(kr["brand"] == brand) & (kr["model"] == model)]
    st.session_state["kr_result"] = dict(
        brand=brand, model=model, base=base, cc=cc, size_class=row["size_class"], model_year=model_year, age=age,
        km=km, owner=owner, asking=asking or None, anchor=anchor,
        mid=base * r, lo=base * rl, hi=base * rh, gov=base * core.gov_rate(age),
        km_effect=base * (r - core.market_ratio(h, age, kmy * max(age, 0.5), owner, anchor)[0]),
        owner_effect=base * (r - core.market_ratio(h, age, km, 1, anchor)[0]),
        next_drop=base * (r - r_next), typical_km=kmy * max(age, 0.5),
        ages=ages, curve=curve, n_reg=len(m), n_active=int(m["active"].sum()),
        top_sido=m["sido"].value_counts().head(3).to_dict(),
        years=m["model_year"].value_counts().sort_index().to_dict(),
    )
    st.session_state["step_kr_price"] = True

res = st.session_state.get("kr_result")
with right:
    st.markdown("##### 2. AI 판별 결과")
    if not res:
        core.insight("왼쪽에서 국내 모델과 매물 정보를 입력하고 **국내 적정가 판별하기**를 눌러 주세요.")
    else:
        asking = res["asking"]
        ratio = asking / res["mid"] if asking else None
        if ratio is None:
            cls, title, msg = "v-none", "적정가만 확인했어요", "판매자 가격을 입력하면 비쌈·적정·저렴 판정을 받을 수 있습니다."
        elif ratio < 0.9:
            cls, title, msg = "v-good", "저렴한 매물", f"AI 국내 시세보다 {(1-ratio)*100:.0f}% 낮습니다. 사고·침수 이력과 정비 기록을 꼭 확인하세요."
        elif ratio <= 1.1:
            cls, title, msg = "v-fair", "적정한 가격", f"AI 국내 시세와 {abs(ratio-1)*100:.0f}% 이내로 차이가 납니다."
        else:
            cls, title, msg = "v-bad", "비싼 매물", f"AI 국내 시세보다 {(ratio-1)*100:.0f}% 높습니다. 아래 근거로 가격 조정을 요청해 보세요."
        st.markdown(f'<div class="verdict {cls}"><h3><span class="dot"></span>{title}</h3>{msg}</div>', unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("AI 국내 시세", core.won(res["mid"]))
        c2.metric("적정 범위 (만 원)", f"{res['lo']/1e4:,.0f}~{res['hi']/1e4:,.0f}")
        c3.metric("판매자 가격", core.won(asking) if asking else "-",
                  delta=f"{(ratio-1)*100:+.0f}% vs AI" if ratio else None, delta_color="inverse")
        d1, d2, d3 = st.columns(3)
        d1.metric("시가표준액 기준가격", core.won(res["base"]), help="서울시 2026년 시가표준액(차량)의 이륜자동차 기준가격")
        d2.metric("정부 시가표준액", core.won(res["gov"]),
                  help=f"기준가격 × 이륜자동차 잔가율 {core.gov_rate(res['age']):.3f} (경과 {res['age']}년)")
        d3.metric("AI 시세 ÷ 시가표준액", f"{res['mid']/res['gov']:.1f}배")
        st.caption(f"모델 연도 {res['model_year']} · {res['km']:,}km · {res['owner']}번째 주인 · "
                   f"시장 잔존율 가정(2년 차) {res['anchor']:.2f}")

if res:
    st.divider()
    t1, t2, t3, t4 = st.tabs(["정부 기준과 AI 시세", "감가 요인", "이 모델 국내 현황", "협상 코치"])
    with t1:
        ages, cv = res["ages"], res["curve"]
        fig = go.Figure()
        fig.add_scatter(x=np.r_[ages, ages[::-1]], y=np.r_[cv[:, 2], cv[::-1, 1]] * res["base"] / 1e4, fill="toself",
                        fillcolor="rgba(31,78,140,.10)", line=dict(width=0), name="AI 적정 범위")
        fig.add_scatter(x=ages, y=cv[:, 0] * res["base"] / 1e4, mode="lines+markers", line=dict(color="#1F4E8C", width=3),
                        name="AI 국내 시세 (평균 주행거리)")
        fig.add_scatter(x=ages, y=[core.gov_rate(a) * res["base"] / 1e4 for a in ages], mode="lines+markers",
                        line=dict(color="#8A94A6", width=2, dash="dash"), name="정부 시가표준액")
        if res["asking"]:
            fig.add_scatter(x=[res["age"]], y=[res["asking"] / 1e4], mode="markers",
                            marker=dict(size=16, color="#F0A202", symbol="star"), name="이 매물 가격")
        fig.update_layout(height=420, margin=dict(t=20, b=10), xaxis_title="경과 연수 (0 = 1년 미만)",
                          yaxis_title="가격 (만 원)", legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig, width="stretch")
        core.insight("정부 시가표준액은 세금을 매기기 위한 값이라 6년이 지나면 기준가격의 10%로 고정됩니다. 실제 중고 시장에서는 "
                "그보다 훨씬 천천히 값이 떨어지기 때문에, 시가표준액만 보고 거래하면 판매자는 손해를, 구매자는 착각을 하기 쉽습니다. "
                "BikeFit은 이 차이를 AI로 메워 줍니다.")
    with t2:
        eff = pd.Series({
            f"주행거리 ({res['km']:,}km, 같은 연식 평균 {res['typical_km']:,.0f}km)": res["km_effect"],
            f"소유주 수 ({res['owner']}번째 주인)": res["owner_effect"],
        }).sort_values()
        fig = go.Figure(go.Bar(x=eff.values / 1e4, y=eff.index, orientation="h",
                               marker_color=["#C44536" if v < 0 else "#2E8B57" for v in eff.values],
                               text=[("+" if v >= 0 else "−") + core.won(abs(v)) for v in eff.values], textposition="outside"))
        lim = max(abs(eff.values).max() / 1e4 * 1.4, 1)
        fig.update_layout(height=230, margin=dict(t=10, b=10, r=100), xaxis_title="가격 영향 (만 원)", xaxis_range=[-lim, lim])
        st.plotly_chart(fig, width="stretch")
        core.insight(f"1년 뒤(평균 주행거리 추가 가정)에는 약 **{core.won(res['next_drop'])}** 더 내려갈 것으로 예상됩니다.")
    with t3:
        a, b2, c = st.columns(3)
        a.metric("국내 누적 등록 (서울·경기 제외)", f"{res['n_reg']:,}대")
        b2.metric("현재 운행 중", f"{res['n_active']:,}대")
        c.metric("많이 등록된 지역", ", ".join(list(res["top_sido"])[:2]) if res["top_sido"] else "-")
        yrs = pd.Series(res["years"]).dropna()
        yrs = yrs[yrs.index >= core.KR_REF_YEAR - 15]
        if len(yrs):
            fig = go.Figure(go.Bar(x=yrs.index.astype(int), y=yrs.values,
                                   marker_color=["#F0A202" if y == res["model_year"] else "#9DB4D6" for y in yrs.index]))
            fig.update_layout(height=300, margin=dict(t=30, b=10), title="모델 연도별 등록 대수 (빨간색 = 이 매물)",
                              xaxis_title="모델 연도", yaxis_title="대수")
            st.plotly_chart(fig, width="stretch")
        st.caption("등록 대수가 많은 모델일수록 중고 매물과 부품을 구하기 쉬워 되팔 때도 유리합니다.")
    with t4:
        tips = []
        if res["asking"] and res["asking"] > res["mid"]:
            tips.append(f"목표가는 **{core.won(res['mid'])}**, 첫 제안은 **{core.won(max(res['lo'], res['mid']*0.93))}** 정도에서 시작하세요.")
        elif res["asking"]:
            tips.append("이미 시세 이하의 가격입니다. 할인보다 사고·침수 이력과 정비 기록 확인에 집중하세요.")
        if res["km_effect"] < -res["base"] * 0.01:
            tips.append(f"주행거리가 같은 연식 평균보다 많아 시세가 약 {core.won(abs(res['km_effect']))} 낮은 매물입니다.")
        if res["owner"] > 1:
            tips.append("소유주가 여러 번 바뀐 매물이니 이전 소유자의 사용 용도(배달 등)를 물어보세요.")
        tips.append(f"1년만 지나도 약 {core.won(res['next_drop'])}이 빠진다는 점도 협상 카드가 됩니다.")
        tips.append("현장 점검: 체인·스프로킷, 타이어 제조연월, 시동 소리, 프레임·포크 휘어짐, 이륜차 사용신고필증과 정비 기록")
        for t in tips:
            st.markdown(f"- {t}")
        msg = (f"안녕하세요, {res['brand']} {res['model']} {res['model_year']}년식 매물 보고 연락드립니다. "
               f"비슷한 연식·주행거리 시세가 {core.won(res['mid'])} 선으로 보여서요. "
               + (f"{core.won(max(res['lo'], res['mid']*0.93))}에 가능할까요?" if res["asking"] and res["asking"] > res["mid"]
                  else "정비 기록 확인 가능하면 바로 거래하고 싶습니다."))
        st.markdown("**바로 보낼 수 있는 메시지**")
        st.code(msg, language=None)

with st.expander("이 가격은 어떻게 계산하나요?"):
    st.markdown(
        f"""
1. **기준가격(국내):** 서울시 2026년 시가표준액(차량) 중 이륜자동차 {cat.shape[0]:,}개 모델의 기준가격. 국토교통부 등록 데이터의 원동기형식으로 모델과 연결했습니다.
2. **정부 시가표준액:** 기준가격 × 이륜자동차 경과연수별 잔가율 (1년 미만 0.717 → 6년 이상 0.10).
3. **AI 국내 시세:** 기준가격 × 시장 잔존율. 시장 잔존율은 해외 중고 매물 {h['n']:,}건(260cc 이하)으로 학습한 **헤도닉 가격 모형**으로 계산합니다.
   같은 모델 계열끼리 비교해 브랜드·모델 차이를 빼고, 상태에 따른 가격 비율만 뽑아낸 회귀 모형입니다.
   - 1년 지날 때마다 **{(np.exp(h['c_age'])-1)*100:+.1f}%**
   - 주행거리가 같은 연식 평균의 2배이면 **{(np.exp(h['c_km']*np.log(2))-1)*100:+.1f}%**
   - 소유주가 1명 늘 때마다 **{(np.exp(h['c_owner'])-1)*100:+.1f}%**
   - 출고 2년 차 잔존율 {core.MARKET_ANCHOR_2Y:.2f}(조정 가능), 적정 범위는 교차검증 오차의 10~90% 구간입니다.
4. **한계:** 국내 실거래 데이터가 공개되어 있지 않아 감가 '비율'은 해외 시장에서 배웠습니다. 260cc 초과 대형 바이크는 인도 데이터의 특수성(로열엔필드 등 고잔존 모델)이 커서 260cc 이하에서 추정한 감가율을 함께 적용합니다. 국내 매물 데이터가 확보되면 같은 구조로 다시 학습할 수 있습니다.
"""
    )
