"""BikeFit 1.0 — AI 중고 오토바이 시세·추천 코치 (Streamlit 진입점)."""
import streamlit as st

import core

st.set_page_config(page_title="BikeFit 1.0", page_icon="🏍️", layout="wide")
core.inject_css()

if not core.check_password():
    st.stop()

pages = {
    "서비스 소개": [
        st.Page("views/home.py", title="홈", icon=":material/home:", default=True),
    ],
    "AI 서비스": [
        st.Page("views/kr_price.py", title="국내 적정가 판별", icon=":material/price_check:"),
        st.Page("views/rider_test.py", title="라이더 성향 진단", icon=":material/two_wheeler:"),
        st.Page("views/price_check.py", title="해외 매물 시세 판별", icon=":material/public:"),
        st.Page("views/deals.py", title="저평가 매물 레이더", icon=":material/radar:"),
    ],
    "데이터 분석": [
        st.Page("views/korea_market.py", title="국내 시장 인사이트", icon=":material/map:"),
        st.Page("views/explore.py", title="해외 매물 데이터 탐색", icon=":material/query_stats:"),
        st.Page("views/model_lab.py", title="AI 모델 비교", icon=":material/model_training:"),
    ],
}
nav = st.navigation(pages)
core.sidebar()
try:
    nav.run()
finally:
    core.sidebar_progress()  # 페이지가 st.stop()으로 끝나도 진행 상태 표시
