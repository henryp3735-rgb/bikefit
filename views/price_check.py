import datetime as dt

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import core

core.page_header("해외 매물 시세 판별", "AI가 학습한 인도 중고 매물(droom.in) 기준으로 적정가, 가격 범위, 감가 요인, 도시별 시세를 보여줍니다. 국내 모델은 '국내 적정가 판별'을 이용하세요.")

df = core.get_used()
bundle = core.get_model_bundle()
groups = bundle["groups"]
CITY_KO = {"Other": "그 밖의 도시"}

# ------------------------------------------------------------------ 입력
names = df["name"].value_counts()
options = sorted(names.index.tolist())
pre = st.session_state.pop("prefill_model", None)
default_name = pre if pre in options else names.index[0]
cities = groups["cities"] + ["Other"]

left, right = st.columns([1, 1.55], gap="large")
with left:
    st.markdown("##### 1. 매물 정보 입력")
    name = st.selectbox("모델", options, index=options.index(default_name),
                        help="모델명을 입력해 검색할 수 있습니다.")
    sub = df[df["name"] == name]
    brand = sub["brand"].iloc[0]
    family = sub["family"].iloc[0]
    cc = float(sub["engine_cc"].median())
    st.caption(f"브랜드 **{brand}** · 배기량 **{cc:,.0f}cc** · 같은 모델 매물 {len(sub)}건 · "
               f"평균 호가 **{core.money(sub['selling_price'].median())}**")

    age = st.slider("출고 후 경과 연수", 1, 20, int(min(max(sub["age"].median(), 1), 20)))
    km = st.number_input("주행거리 (km)", 0, 200000, int(sub["km_driven"].median() // 100 * 100), 500)
    owner = st.selectbox("소유주 수", [1, 2, 3, 4], format_func=lambda x: f"{x}번째 주인" if x < 4 else "4번째 이상")
    top_city = sub["city"].mode()[0] if sub["city"].mode()[0] in cities else "Delhi"
    city = st.selectbox("판매 도시", cities, index=cities.index(top_city),
                        format_func=lambda c: CITY_KO.get(c, c))
    asking_disp = st.number_input(
        f"판매자가 부른 가격 ({core.money_unit()}, 0이면 생략)", 0.0, value=float(round(core.to_display(sub["selling_price"].median()), -3)),
        step=10000.0 if core.currency() == "KRW" else 1000.0)
    go_btn = st.button("AI 시세 판별하기", type="primary", width="stretch")


def make_row(**kw):
    base = dict(name=name, brand=brand, family=family, engine_cc=cc, age=age,
                km_driven=km, owner_n=owner, city=city)
    base.update(kw)
    return base


if go_btn:
    rows = pd.DataFrame([make_row()])
    mid, lo, hi = (v[0] for v in core.predict(bundle, rows))

    km_per_year = float((df["km_driven"] / df["age"].clip(lower=1)).median())
    typical_km = km_per_year * age
    city_common = df["city"].mode()[0]
    variants = pd.DataFrame([
        make_row(km_driven=typical_km),
        make_row(owner_n=1),
        make_row(city=city_common),
        make_row(age=age + 1, km_driven=km + km_per_year),
    ])
    vmid, _, _ = core.predict(bundle, variants)
    effects = {
        f"주행거리 ({km:,.0f}km, 같은 연식 평균 {typical_km:,.0f}km)": mid - vmid[0],
        f"소유주 수 ({owner}번째 주인)": mid - vmid[1],
        f"판매 도시 ({CITY_KO.get(city, city)}, 기준 {city_common})": mid - vmid[2],
    }
    next_year_drop = mid - vmid[3]

    ages = np.arange(1, max(12, age + 3) + 1)
    curve_rows = pd.DataFrame([make_row(age=a, km_driven=km_per_year * a) for a in ages])
    cmid, clo, chi = core.predict(bundle, curve_rows)

    city_rows = pd.DataFrame([make_row(city=c) for c in groups["cities"]])
    city_mid, _, _ = core.predict(bundle, city_rows)

    st.session_state["price_result"] = dict(
        name=name, brand=brand, cc=cc, age=age, km=km, owner=owner, city=city,
        asking=core.from_display(asking_disp) if asking_disp > 0 else None,
        mid=mid, lo=lo, hi=hi, effects=effects, next_year_drop=next_year_drop,
        ages=ages, cmid=cmid, clo=clo, chi=chi, n_same=len(sub),
        city_names=groups["cities"], city_mid=city_mid,
        model=bundle["best"], mape=float(bundle["metrics"].iloc[0]["MAPE(%)"]),
    )
    st.session_state["step_price_global"] = True

res = st.session_state.get("price_result")
if not res:
    with right:
        st.markdown("##### 2. AI 판별 결과")
        core.insight("왼쪽에 매물 정보를 입력하고 **AI 시세 판별하기**를 눌러 주세요. 기본값은 해당 모델의 평균적인 매물입니다.")
else:
    with right:
        st.markdown("##### 2. AI 판별 결과")

        asking = res["asking"]
        ratio = asking / res["mid"] if asking else None
        if ratio is None:
            cls, title, msg = "v-none", "적정가만 확인했어요", "판매자 가격을 입력하면 비쌈·적정·저렴 판정을 받을 수 있습니다."
        elif ratio < 0.9:
            cls, title, msg = "v-good", "저렴한 매물", f"AI 적정가보다 {(1-ratio)*100:.0f}% 낮습니다. 사고 이력이나 정비 상태를 꼭 확인한 뒤 빠르게 결정해도 좋은 가격입니다."
        elif ratio <= 1.1:
            cls, title, msg = "v-fair", "적정한 가격", f"AI 적정가와 {abs(ratio-1)*100:.0f}% 이내로 차이가 납니다. 시세에 맞는 가격이니 소폭 협상을 시도해 보세요."
        else:
            cls, title, msg = "v-bad", "비싼 매물", f"AI 적정가보다 {(ratio-1)*100:.0f}% 높습니다. 아래 협상 근거로 가격 조정을 요청하거나 다른 매물과 비교해 보세요."
        st.markdown(f'<div class="verdict {cls}"><h3><span class="dot"></span>{title}</h3>{msg}</div>', unsafe_allow_html=True)

        m1, m2, m3 = st.columns(3)
        m1.metric("AI 적정가", core.money(res["mid"]))
        m2.metric(f"적정 범위 (80%, {core.range_unit()})", core.money_range(res["lo"], res["hi"]))
        m3.metric("판매자 가격", core.money(asking) if asking else "-",
                  delta=f"{(ratio-1)*100:+.0f}% vs AI" if ratio else None, delta_color="inverse")

        if ratio:
            g = go.Figure(go.Indicator(
                mode="gauge+number", value=min(max(ratio * 100, 50), 160),
                number={"suffix": "%", "font": {"size": 34}},
                title={"text": "AI 적정가 대비 판매자 가격", "font": {"size": 14}},
                gauge={"axis": {"range": [50, 160]}, "bar": {"color": "#16202C", "thickness": .25},
                       "steps": [{"range": [50, 90], "color": "#c8efd9"}, {"range": [90, 110], "color": "#d6e3ff"},
                                 {"range": [110, 160], "color": "#f8d2d2"}]}))
            g.update_layout(height=250, margin=dict(t=50, b=0, l=30, r=30))
            st.plotly_chart(g, width="stretch")

        st.caption(f"모델: {res['model']} · 테스트 평균 오차 {res['mape']:.1f}% · 같은 모델 학습 매물 {res['n_same']}건"
                   + (" · 같은 모델 매물이 적어 범위가 넓을 수 있습니다" if res["n_same"] < 10 else ""))

    st.divider()
    t1, t2, t4, t3 = st.tabs(["감가 요인", "감가 곡선", "도시별 시세", "협상 코치"])

    with t1:
        eff = pd.Series(res["effects"]).sort_values()
        colors = ["#C44536" if v < 0 else "#2E8B57" for v in eff.values]
        fig = go.Figure(go.Bar(x=[core.to_display(v) for v in eff.values], y=eff.index, orientation="h",
                               marker_color=colors, text=[("+" if v >= 0 else "−") + core.money(abs(v)) for v in eff.values],
                               textposition="outside"))
        fig.update_xaxes(range=[min(0, core.to_display(eff.min()) * 1.35), max(0, core.to_display(eff.max()) * 1.35)])
        fig.update_layout(height=280, margin=dict(t=10, b=10, l=10, r=110),
                          xaxis_title=f"가격 영향 ({core.money_unit()})")
        st.plotly_chart(fig, width="stretch")
        st.caption("각 조건을 '평균적인 매물'(같은 연식 평균 주행거리, 1인 소유, 매물이 가장 많은 도시)로 바꿨을 때 AI 적정가가 얼마나 달라지는지를 계산했습니다. 빨간색은 가격을 낮추는 요인입니다.")
        core.insight(f"이 매물은 1년 뒤(주행거리 평균만큼 증가 가정) 약 **{core.money(res['next_year_drop'])}** 더 떨어질 것으로 예상됩니다.")

    with t2:
        ages = res["ages"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=np.r_[ages, ages[::-1]], y=core.to_display(np.r_[res["chi"], res["clo"][::-1]]),
                                 fill="toself", fillcolor="rgba(31,78,140,.10)", line=dict(width=0), name="적정 범위"))
        fig.add_trace(go.Scatter(x=ages, y=core.to_display(res["cmid"]), mode="lines+markers",
                                 line=dict(color="#1F4E8C", width=3), name="AI 적정가"))
        age_now = res["age"]
        if res["asking"]:
            fig.add_trace(go.Scatter(x=[age_now], y=[core.to_display(res["asking"])], mode="markers",
                                     marker=dict(size=16, color="#F0A202", symbol="star"), name="이 매물 가격"))
        fig.update_layout(height=400, margin=dict(t=20, b=10), xaxis_title="출고 후 경과 연수",
                          yaxis_title=f"가격 ({core.money_unit()})")
        st.plotly_chart(fig, width="stretch")
        st.caption(f"{res['name']}을(를) 매년 평균 주행거리만큼 탔다고 가정했을 때의 경과 연수별 AI 시세입니다.")

    with t4:
        cdf = pd.DataFrame({"도시": res["city_names"], "AI 적정가": core.to_display(res["city_mid"])}).sort_values("AI 적정가")
        colors = ["#F0A202" if c == res["city"] else "#9DB4D6" for c in cdf["도시"]]
        fig = go.Figure(go.Bar(x=cdf["AI 적정가"], y=cdf["도시"], orientation="h", marker_color=colors,
                               text=[core.money(core.from_display(v)) for v in cdf["AI 적정가"]], textposition="outside"))
        fig.update_layout(height=560, margin=dict(t=10, b=10, r=90), xaxis_title=f"AI 적정가 ({core.money_unit()})")
        st.plotly_chart(fig, width="stretch")
        cheap, dear = cdf.iloc[0], cdf.iloc[-1]
        gap = (dear["AI 적정가"] / cheap["AI 적정가"] - 1) * 100
        core.insight(f"같은 조건의 {res['name']}이(가) **{cheap['도시']}**에서 가장 싸고 **{dear['도시']}**에서 가장 비쌉니다 "
                f"(차이 약 {gap:.0f}%). 시세가 낮은 지역 매물을 찾으면 그만큼 아낄 수 있습니다.")

    with t3:
        tips = []
        if res["asking"] and res["asking"] > res["mid"]:
            target = res["mid"]
            opening = max(res["lo"], res["mid"] * 0.93)
            tips.append(f"목표가는 **{core.money(target)}**, 첫 제안은 **{core.money(opening)}** 정도에서 시작하세요.")
        elif res["asking"]:
            tips.append("이미 시세 이하의 가격입니다. 무리한 할인 요구보다 정비 이력·사고 여부 확인에 집중하세요.")
        for k, v in res["effects"].items():
            if v < -res["mid"] * 0.02:
                tips.append(f"{k.split(' (')[0]} 조건 때문에 시세가 약 {core.money(abs(v))} 낮아지는 매물입니다. 이 점을 근거로 제시하세요.")
        tips.append(f"1년만 지나도 약 {core.money(res['next_year_drop'])}가 빠지는 모델이라는 점도 협상 카드가 됩니다.")
        tips.append("현장 점검: 체인·스프로킷 마모, 타이어 제조연월, 엔진 시동 소리, 프레임·포크 휘어짐, 서류(등록증·정비 기록)")
        for t in tips:
            st.markdown(f"- {t}")

        if res["asking"] and res["asking"] > res["mid"]:
            script = (f"안녕하세요, {res['name']} 매물 보고 연락드립니다. 비슷한 연식·주행거리 매물 시세를 찾아보니 "
                      f"{core.money(res['mid'])} 선이더라고요. 직거래로 바로 진행할 수 있으니 "
                      f"{core.money(max(res['lo'], res['mid']*0.93))}에 가능할까요?")
        else:
            script = (f"안녕하세요, {res['name']} 매물 관심 있어서 연락드립니다. 정비 기록과 사고 이력 확인 가능할까요? "
                      "확인되면 바로 거래하고 싶습니다.")
        st.markdown("**바로 보낼 수 있는 메시지**")
        st.code(script, language=None)

        with st.expander("생성형 AI로 맞춤 협상 메시지 만들기 (OpenAI API 키 필요)"):
            st.caption("API 키는 저장되지 않으며 이번 요청에만 사용됩니다.")
            key = st.text_input("OpenAI API Key", type="password")
            gpt_model = st.text_input("모델 이름", "gpt-4o-mini")
            tone = st.radio("말투", ["정중하게", "친근하게", "단호하게"], horizontal=True)
            if st.button("메시지 생성") and key:
                try:
                    from openai import OpenAI
                    facts = (f"모델 {res['name']}, 출고 {res['age']}년 차, 주행 {res['km']:,}km, {res['owner']}번째 주인, "
                             f"판매자 가격 {core.money(res['asking']) if res['asking'] else '미정'}, "
                             f"AI 적정가 {core.money(res['mid'])} (범위 {core.money(res['lo'])}~{core.money(res['hi'])}), "
                             f"1년 후 예상 하락 {core.money(res['next_year_drop'])}")
                    client = OpenAI(api_key=key)
                    out = client.chat.completions.create(model=gpt_model, messages=[
                        {"role": "system", "content": "너는 중고 오토바이 거래 협상 코치다. 한국어로 판매자에게 보낼 짧은 메시지 2개와 대면 협상 팁 3개를 써라. 사실을 지어내지 마라."},
                        {"role": "user", "content": f"{facts}. 말투: {tone}."}])
                    st.markdown(out.choices[0].message.content)
                except Exception as e:  # noqa: BLE001
                    st.error(f"생성에 실패했습니다: {e}")

    # ------------------------------------------------------------------ 보고서
    rows_html = "".join(f"<tr><td>{k}</td><td>{('+' if v >= 0 else '−') + core.money(abs(v))}</td></tr>"
                        for k, v in res["effects"].items())
    report = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>BikeFit 시세 리포트</title>
    <style>body{{font-family:'Malgun Gothic',sans-serif;max-width:760px;margin:40px auto;color:#16202C}}
    h1{{color:#1F4E8C}} table{{border-collapse:collapse;width:100%}} td,th{{border:1px solid #dde3ee;padding:8px}}
    .box{{background:#f5f8ff;border:1px solid #dde7fb;border-radius:12px;padding:16px;margin:12px 0}}</style></head><body>
    <h1>BikeFit 1.0 · AI 시세 리포트</h1><p>발행일 {dt.date.today()}</p>
    <div class="box"><b>{res['name']}</b> · 출고 {res['age']}년 차 · {res['km']:,}km · {res['city']} · {res['owner']}번째 주인</div>
    <table><tr><th>AI 적정가</th><td>{core.money(res['mid'])}</td></tr>
    <tr><th>적정 범위(80%)</th><td>{core.money(res['lo'])} ~ {core.money(res['hi'])}</td></tr>
    <tr><th>판매자 가격</th><td>{core.money(res['asking']) if res['asking'] else '-'}</td></tr>
    <tr><th>1년 후 예상 하락</th><td>{core.money(res['next_year_drop'])}</td></tr></table>
    <h3>감가 요인</h3><table>{rows_html}</table>
    <p style="color:#6b7280;font-size:12px">모델: {res['model']} (테스트 평균 오차 {res['mape']:.1f}%).
    학습 데이터: Kaggle Used Bikes Prices in India(droom.in 매물, 인도 시장). 실제 거래 전 차량 상태를 반드시 확인하세요.</p></body></html>"""
    st.download_button("시세 리포트 다운로드 (HTML)", report.encode("utf-8"), "bikefit_report.html", "text/html")
