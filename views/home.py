import streamlit as st

import core

core.hero(
    "AI로 찾는 나에게 딱 맞는 바이크",
    "BikeFit", "1.0",
    "국내 공공데이터와 AI로 중고 오토바이의 적정가를 판별하고, 라이더 성향에 맞는 바이크를 추천해 바가지 없는 거래를 돕습니다.",
)

used = core.get_used()
kr = core.get_kr()
cat = core.kr_models()
bundle = core.get_model_bundle()
m = bundle["metrics"].iloc[0]

c1, c2, c3, c4 = st.columns(4)
c1.metric("국내 등록 데이터", f"{len(kr)/10000:,.0f}만 대", help="국토교통부 이륜자동차정보 (서울·경기 제외, 2013년 이후 신고분)")
c2.metric("시세 판별 가능한 국내 모델", f"{len(cat):,}개", help="시가표준액 기준가격과 연결된 모델")
c3.metric("AI 학습 매물", f"{len(used):,}건", help="Kaggle droom.in 중고 매물 (중복 제거)")
c4.metric("AI 시세 정확도", f"오차 {m['MAPE(%)']:.1f}%", help=f"최적 모델: {m['모델']} (테스트셋 평균 절대 백분율 오차)")

st.markdown("#### 왜 BikeFit인가요?")
st.write(
    "중고 오토바이는 같은 모델이라도 연식, 주행거리, 소유주 수에 따라 가격 차이가 크지만, 자동차와 달리 믿을 만한 시세 정보가 거의 없습니다. "
    "정부가 공개하는 **시가표준액**은 세금 기준이라 6년이 지나면 신차 기준가격의 10%로 고정되어 실제 시세와 크게 다릅니다. "
    "BikeFit은 국내 시가표준액을 출발점으로, 중고 매물로 학습한 AI가 **상태에 따른 실제 시장 가치**를 추정합니다. "
    "처음 바이크를 사는 사람에게는 **라이더 성향 진단**으로 맞는 바이크를 찾아줍니다."
)

st.markdown("#### 핵심 기능")
a, b, c = st.columns(3)
with a:
    core.card("🇰🇷 국내 적정가 판별", "국내 등록 모델을 고르고 연식·주행거리를 입력하면 AI 국내 시세, 정부 시가표준액과의 비교, 비쌈·적정·저렴 판정, 협상 메시지까지 제공합니다.")
    st.page_link("views/kr_price.py", label="국내 적정가 판별 바로가기", icon="➡️")
with b:
    core.card("🧭 라이더 성향 진단", "9개 질문으로 16가지 라이더 유형을 진단하고, 성향·예산·국내 인기도를 반영해 바이크 5대를 추천합니다.")
    st.page_link("views/rider_test.py", label="성향 진단 시작하기", icon="➡️")
with c:
    core.card("📊 국내 시장 인사이트", "131만 대 등록 데이터로 인기 브랜드·모델, 연도별 추이, 지역별 현황, 차급별 사용 기간(생존 분석)을 보여줍니다.")
    st.page_link("views/korea_market.py", label="인사이트 보기", icon="➡️")

st.markdown("#### 서비스 흐름")
steps = st.columns(5)
labels = [
    ("1", "데이터 결합", "국내 등록·시가표준액 + 해외 중고 매물"),
    ("2", "AI 학습", "3개 모델 비교, 최적 모델 선택"),
    ("3", "국내 적정가", "기준가격 × AI 시장 잔존율"),
    ("4", "판정·협상", "비쌈·적정·저렴, 협상 메시지"),
    ("5", "추천·인사이트", "성향 맞춤 추천, 시장 분석"),
]
for col, (n, t, d) in zip(steps, labels):
    with col:
        core.card(f"STEP {n}. {t}", d)

st.markdown("#### 비즈니스 모델")
l, r = st.columns([1.1, 1])
with l:
    st.markdown(
        """
| 고객 | 제공 가치 | 수익 방식 |
|---|---|---|
| 개인 구매자 | 바가지 방지, 협상 근거 | 상세 시세 리포트 건당 결제 |
| 중고 거래 플랫폼 | 매물별 **AI 적정가 배지**로 신뢰도 향상 | 매물 수 기반 API 이용료 |
| 바이크 딜러 | 적정 매입가 산정, 지역별 수요 분석 | 월 구독 (대량 판별·시장 분석) |
| 보험·리스사 | 차량 가치 평가, 잔존가치 예측 | 데이터 라이선스 |
"""
    )
with r:
    st.markdown("**수익 시뮬레이터** (가정값을 직접 바꿔 보세요)")
    visitors = st.slider("월 방문자 수", 1000, 100000, 20000, 1000)
    conv = st.slider("리포트 구매 전환율 (%)", 0.5, 10.0, 2.0, 0.5)
    price_won = st.slider("리포트 단가 (원)", 1000, 10000, 3000, 500)
    dealers = st.slider("구독 딜러 수", 0, 300, 40, 5)
    sub_won = st.slider("딜러 월 구독료 (원)", 10000, 200000, 49000, 1000)
    revenue = visitors * conv / 100 * price_won + dealers * sub_won
    st.metric("예상 월 매출", f"{revenue/10000:,.0f}만 원", help="모든 값은 설명용 가정입니다.")

st.markdown("#### 데이터 출처")
st.markdown(
    f"- 국내 이륜차 등록: [공공데이터포털 · 국토교통부_이륜자동차정보 서울경기 외]({core.KR_REG_SOURCE}) (약 131만 건, 2013년~)\n"
    f"- 국내 기준가격·잔가율: [서울 열린데이터광장 · 서울특별시 시가표준액(차량) 2026]({core.SIGA_SOURCE}) (이륜자동차 4,808건)\n"
    f"- 중고 매물(AI 학습): [Kaggle · Used Bikes Prices in India]({core.USED_SOURCE}) (droom.in 매물, 중복 제거 후 7,290건)\n"
    f"- 신차 스펙(성향 추천): [Kaggle · MotorBikes in Indian Market 2022]({core.SPEC_SOURCE})\n"
    "- 국내 중고 실거래가는 공개 데이터가 없어, 가격의 '출발점'은 국내 시가표준액으로, '상태에 따른 감가 비율'은 해외 매물 AI로 추정했습니다."
)
