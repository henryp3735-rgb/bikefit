import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import core

core.page_header("AI 모델 비교", "세 가지 머신러닝 모델로 중고 시세를 학습하고 성능을 비교해, 가장 정확한 모델을 서비스에 사용합니다.")

with st.expander("⚙️ 학습 설정 (하이퍼파라미터)", expanded=False):
    p = dict(st.session_state.get("model_params", core.DEFAULT_PARAMS))
    a, b, c = st.columns(3)
    with a:
        st.markdown("**Random Forest**")
        p["rf_trees"] = st.slider("트리 개수", 50, 600, p["rf_trees"], 50)
        p["rf_depth"] = st.slider("최대 깊이 (0 = 제한 없음)", 0, 30, p["rf_depth"])
    with b:
        st.markdown("**Gradient Boosting**")
        p["gb_lr"] = st.select_slider("학습률", [0.01, 0.03, 0.05, 0.1, 0.2], p["gb_lr"])
        p["gb_iter"] = st.slider("반복 횟수", 50, 800, p["gb_iter"], 50)
    with c:
        st.markdown("**데이터 분할**")
        p["test_size"] = st.select_slider("테스트 비율", [0.2, 0.25, 0.3], p["test_size"])
        p["seed"] = st.number_input("Random seed", 0, 9999, p["seed"])
    if st.button("이 설정으로 다시 학습", type="primary"):
        st.session_state["model_params"] = p
        st.rerun()

bundle = core.get_model_bundle()
metrics = bundle["metrics"].copy()
best = bundle["best"]

st.markdown(f"#### 성능 비교  ·  학습 {bundle['n_train']:,}건 / 테스트 {bundle['n_test']:,}건")
show = metrics.copy()
show["MAE"] = show["MAE"].map(core.money)
st.dataframe(
    show.style.format({"R²": "{:.3f}", "MAPE(%)": "{:.1f}", "오차 10% 이내 비율(%)": "{:.1f}"})
    .apply(lambda r: ["background-color:#eaf1ff; font-weight:700" if r["모델"] == best else "" for _ in r], axis=1),
    width="stretch", hide_index=True,
)
st.success(f"**{best}** 모델이 테스트셋에서 평균 오차 {metrics.iloc[0]['MAPE(%)']:.1f}%로 가장 정확해 "
           "적정가 판별 서비스에 사용됩니다. R²는 소수의 고가 바이크 오차에 크게 좌우되므로, 일반 매물 기준 정확도인 "
           "평균 오차율(MAPE)로 최종 모델을 고릅니다. 가격 범위(하위 10%~상위 10%)는 분위수 부스팅 모델로 따로 추정합니다.")

l, r = st.columns(2)
with l:
    fig = px.bar(metrics, x="모델", y="MAPE(%)", text_auto=".1f", color="모델",
                 color_discrete_sequence=["#2563eb", "#93b4f5", "#c9d7f7"])
    fig.update_layout(height=360, showlegend=False, title="평균 오차율 (낮을수록 좋음)", margin=dict(t=50, b=10))
    st.plotly_chart(fig, width="stretch")
with r:
    fig = px.bar(metrics, x="모델", y="R²", text_auto=".3f", color="모델",
                 color_discrete_sequence=["#2563eb", "#93b4f5", "#c9d7f7"])
    fig.update_layout(height=360, showlegend=False, title="설명력 R² (높을수록 좋음)", margin=dict(t=50, b=10),
                      yaxis_range=[0, 1])
    st.plotly_chart(fig, width="stretch")

st.markdown("#### 예측값 vs 실제값")
sel = st.selectbox("모델 선택", metrics["모델"].tolist())
act = core.to_display(bundle["test_actual"])
pred = core.to_display(bundle["test_preds"][sel])
fig = go.Figure()
fig.add_trace(go.Scatter(x=act, y=pred, mode="markers", marker=dict(color="#2563eb", opacity=.55), name="테스트 매물"))
lim = [min(act.min(), pred.min()), max(act.max(), pred.max())]
fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(dash="dash", color="#9aa4b8"), name="완벽한 예측"))
fig.update_xaxes(type="log", title=f"실제 거래가 ({core.money_unit()})")
fig.update_yaxes(type="log", title=f"AI 예측가 ({core.money_unit()})")
fig.update_layout(height=440, margin=dict(t=20, b=10))
st.plotly_chart(fig, width="stretch")
st.caption("점이 점선에 가까울수록 정확한 예측입니다. 가격 차이가 커서 로그 축을 사용했습니다.")

st.markdown("#### 무엇이 가격을 결정하나? (변수 중요도)")
imp = bundle["importance"]
fig = px.bar(imp, x="중요도", y="변수", orientation="h", color_discrete_sequence=["#2563eb"])
fig.update_layout(height=360, margin=dict(t=10, b=10))
st.plotly_chart(fig, width="stretch")
st.caption(f"{best} 모델에서 각 변수 값을 무작위로 섞었을 때 R²가 얼마나 떨어지는지(순열 중요도)를 측정했습니다.")

st.download_button("성능 비교표 CSV 다운로드", metrics.to_csv(index=False).encode("utf-8-sig"),
                   "bikefit_model_metrics.csv", "text/csv")
