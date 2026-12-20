import numpy as np
import pandas as pd
import streamlit as st

import core

core.page_header("라이더 성향 진단", "9개 질문으로 16가지 라이더 유형을 진단하고, 신차 스펙 데이터에서 성향과 예산에 맞는 바이크를 추천합니다.")

specs = core.get_specs()
used = core.get_used()

# 예산 선택지 (루피 기준 → 표시 통화로 변환)
BUDGETS_INR = [80000, 120000, 160000, 220000, 300000, 450000, 700000, 1000000, 1500000, 2500000, 8000000]

QUESTIONS = [
    dict(key="q1", dim="exp", title="라이딩 경력은 어느 정도인가요?", kind="choice",
         options=["처음 타 봐요", "1년 미만", "1~3년", "3년 이상"], scores=[0, 35, 70, 100]),
    dict(key="q2", dim="exp", title="고속도로나 빠른 코너링에 자신이 있나요?", kind="scale",
         left="전혀 아니다", right="매우 그렇다"),
    dict(key="q3", dim="use", title="바이크를 주로 어디에 쓸 건가요?", kind="scale",
         left="출퇴근·시내 이동", right="주말 장거리 투어"),
    dict(key="q4", dim="use", title="한 번 탈 때 보통 얼마나 달리나요?", kind="choice",
         options=["10km 미만", "10~50km", "50~150km", "150km 이상"], scores=[0, 30, 70, 100]),
    dict(key="q5", dim="perf", title="둘 중 더 중요한 것은?", kind="scale",
         left="연비·유지비", right="출력·가속감"),
    dict(key="q6", dim="perf", title="디자인과 브랜드 감성에 돈을 더 쓸 의향이 있나요?", kind="scale",
         left="전혀 없다", right="충분히 있다"),
    dict(key="q7", dim="body", title="무거운 차체를 세우고 끌고 다니는 것이 부담되나요?", kind="scale",
         left="많이 부담된다", right="전혀 괜찮다"),
    dict(key="q8", dim="body", title="둘 중 더 원하는 느낌은?", kind="scale",
         left="골목에서도 가볍게", right="고속에서 묵직하게"),
    dict(key="q9", dim=None, title="예산은 어느 정도인가요? (신차 기준)", kind="budget"),
]

DIMS = {
    "exp": ("N", "입문", "X", "숙련"),
    "use": ("C", "시티", "T", "투어"),
    "perf": ("E", "실속", "P", "퍼포먼스"),
    "body": ("L", "경쾌", "H", "묵직"),
}
TYPE_NAMES = {
    "NCEL": "알뜰 시티 커뮤터", "NCEH": "든든한 출퇴근러", "NCPL": "스타일리시 도심 라이더", "NCPH": "도심 크루저 입문자",
    "NTEL": "가성비 로드 트리퍼", "NTEH": "우직한 첫 투어러", "NTPL": "설렘 가득 주말 여행자", "NTPH": "꿈꾸는 그랜드 투어러",
    "XCEL": "골목 마스터", "XCEH": "노련한 실속파", "XCPL": "스트리트 파이터", "XCPH": "도심 머슬 라이더",
    "XTEL": "효율 장거리 러너", "XTEH": "베테랑 어드벤처러", "XTPL": "와인딩 헌터", "XTPH": "대륙 횡단 투어러",
}
PHRASES = {
    "N": "아직 바이크에 익숙해지는 단계라 다루기 쉬운 배기량이 안전하고",
    "X": "경험이 충분해 출력이 높은 바이크도 여유 있게 다룰 수 있으며",
    "C": "짧은 시내 이동이 많아 기동성과 편의성이 중요하고",
    "T": "장거리 주행을 즐겨 고속 안정감과 편안한 자세가 중요하며",
    "E": "연비와 유지비를 꼼꼼히 따지는 실속형이고",
    "P": "가속감과 디자인에서 오는 즐거움을 중시하며",
    "L": "가볍고 경쾌한 차체를 선호합니다.",
    "H": "묵직하고 안정적인 차체를 선호합니다.",
}

if "rq" not in st.session_state:
    st.session_state["rq"] = 0
    st.session_state["ra"] = {}
idx = st.session_state["rq"]
answers = st.session_state["ra"]


def scale_score(v):
    return (v - 1) / 4 * 100


# ------------------------------------------------------------------ 설문 단계
def show_question():
    q = QUESTIONS[idx]
    st.progress(idx / len(QUESTIONS), text=f"질문 {idx+1} / {len(QUESTIONS)}")
    _, mid, _ = st.columns([0.6, 2, 0.6])
    with mid:
        with st.container(border=True):
            st.markdown(f"<div class='step'>QUESTION {idx+1}</div>", unsafe_allow_html=True)
            st.markdown(f"### {q['title']}")
            if q["kind"] == "choice":
                prev = answers.get(q["key"], q["options"][0])
                val = st.radio("선택", q["options"], index=q["options"].index(prev), label_visibility="collapsed")
            elif q["kind"] == "scale":
                c1, c2, c3 = st.columns([1, 3, 1])
                c1.markdown(f"<div style='text-align:right;padding-top:28px'>{q['left']}</div>", unsafe_allow_html=True)
                with c2:
                    val = st.slider("정도", 1, 5, answers.get(q["key"], 3), label_visibility="collapsed")
                c3.markdown(f"<div style='padding-top:28px'>{q['right']}</div>", unsafe_allow_html=True)
            else:
                labels = [core.money(b) for b in BUDGETS_INR[:-1]] + ["제한 없음"]
                prev = answers.get(q["key"], BUDGETS_INR[3])
                pick = st.select_slider("예산", labels, value=labels[BUDGETS_INR.index(prev)], label_visibility="collapsed")
                val = BUDGETS_INR[labels.index(pick)]
                st.caption("데이터는 인도 신차 가격 기준이며, 사이드바 환율로 환산해 보여줍니다.")
            b1, b2 = st.columns(2)
            if b1.button("← 이전", disabled=idx == 0, width="stretch"):
                answers[q["key"]] = val
                st.session_state["rq"] -= 1
                st.rerun()
            last = idx == len(QUESTIONS) - 1
            if b2.button("결과 보기" if last else "다음 →", type="primary", width="stretch"):
                answers[q["key"]] = val
                st.session_state["rq"] += 1
                st.rerun()



def show_result():
    dim_scores = {d: [] for d in DIMS}
    for q in QUESTIONS:
        if q["dim"] is None:
            continue
        v = answers[q["key"]]
        s = q["scores"][q["options"].index(v)] if q["kind"] == "choice" else scale_score(v)
        dim_scores[q["dim"]].append(s)
    dim = {d: float(np.mean(v)) for d, v in dim_scores.items()}
    code = "".join(DIMS[d][2] if dim[d] > 50 else DIMS[d][0] for d in DIMS)
    budget = answers["q9"]
    st.session_state["step_rider"] = True

    # 목표 배기량·무게
    t = 0.45 * dim["exp"] + 0.35 * dim["perf"] + 0.20 * dim["use"]
    target_cc = 100 * 12 ** ((t / 100) ** 1.4)
    if dim["exp"] <= 50:
        target_cc = min(target_cc, 400)
    target_w = 120 + dim["body"] / 100 * 130

    cand = specs[specs["price"] <= budget].copy()
    over_budget = cand.empty
    if over_budget:
        cand = specs.nsmallest(15, "price").copy()
    cand["cc_fit"] = np.exp(-(np.log(cand["cc"] / target_cc)) ** 2 / (2 * 0.35 ** 2))
    if dim["exp"] <= 50:
        cand.loc[cand["cc"] > 500, "cc_fit"] *= 0.3
    cand["w_fit"] = np.exp(-((cand["weight"] - target_w) / 45) ** 2 / 2)
    cand["mil"] = cand["mileage"].rank(pct=True)
    cand["bud"] = 1 - (np.abs(cand["price"] / budget - 0.8) if budget < BUDGETS_INR[-1] else 0)
    eco = (100 - dim["perf"]) / 100
    kshare = core.kr_brand_share()
    cand["kr_share"] = cand["brand"].str.lower().map(kshare).fillna(0.0)
    cand["kr"] = np.sqrt(cand["kr_share"] / max(kshare.values()))
    cand["score"] = (0.40 * cand["cc_fit"] + 0.22 * cand["w_fit"] + 0.13 * (eco * cand["mil"] + (1 - eco) * 0.5)
                     + 0.15 * cand["bud"].clip(0, 1) + 0.10 * cand["kr"])
    # 같은 브랜드는 최대 2대까지만 추천해 선택지를 다양하게
    ranked = cand.sort_values("score", ascending=False)
    top = ranked[ranked.groupby("brand").cumcount() < 2].head(5)

    # ------------------------------------------------------------------ 결과 화면
    l, r = st.columns([1, 1.3], gap="large")
    with l:
        with st.container(border=True):
            st.markdown("<div class='step'>당신의 라이더 유형</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='typecode'>{code}</div>", unsafe_allow_html=True)
            st.markdown(f"### {TYPE_NAMES[code]}")
            st.write(" ".join(PHRASES[c] for c in code))
            bars = ""
            for d, (lc, ln, rc, rn) in DIMS.items():
                v = dim[d]
                left, width = (50, v - 50) if v >= 50 else (v, 50 - v)
                bars += (f"<div class='dimrow'><div class='dimlab r'>{ln}({lc})</div><div class='dimbar'>"
                         f"<div class='dimfill' style='left:{left}%;width:{max(width,1.5)}%'></div>"
                         f"<div style='position:absolute;left:50%;top:0;bottom:0;width:2px;background:#c3cbe0'></div></div>"
                         f"<div class='dimlab'>{rn}({rc})</div></div>")
            st.markdown(bars, unsafe_allow_html=True)
            st.caption(f"추천 기준 · 목표 배기량 약 {target_cc:,.0f}cc · 목표 무게 약 {target_w:,.0f}kg · 예산 "
                       f"{'제한 없음' if budget >= BUDGETS_INR[-1] else core.money(budget)}")
        if st.button("다시 진단하기", width="stretch"):
            st.session_state["rq"] = 0
            st.session_state["ra"] = {}
            st.rerun()

    with r:
        st.markdown("#### 나에게 맞는 바이크 TOP 5")
        if over_budget:
            core.insight("예산 안에 맞는 신차가 데이터에 없어, 가장 저렴한 모델 중에서 추천했습니다. 아래 중고 시세도 확인해 보세요.")
        used_fams = used.groupby("family")["name"].agg(lambda s: s.value_counts().index[0])
        for rank, (_, b) in enumerate(top.iterrows(), 1):
            fit = b["score"] / top["score"].max() * 96
            reasons = [f"배기량 {b['cc']:,.0f}cc (목표 {target_cc:,.0f}cc)",
                       f"무게 {b['weight']:,.0f}kg · {'가벼운 편' if b['weight'] < 150 else '안정적인 무게감' if b['weight'] < 210 else '묵직한 차체'}",
                       f"연비 {b['mileage']:,.0f}km/L"]
            if b["kr_share"] >= 0.005:
                reasons.append(f"국내 운행 점유율 {b['kr_share']*100:.1f}%")
            with st.container(border=True):
                a1, a2 = st.columns([3, 1])
                a1.markdown(f"**{rank}. {b['model_name']}**  \n" + " · ".join(reasons))
                a2.metric("적합도", f"{fit:.0f}%")
                fam = core.extract_family(b["model_name"], b["brand"])
                c1, c2 = st.columns(2)
                c1.markdown(f"신차가 **{core.money(b['price'])}**")
                if fam in used_fams.index:
                    if c2.button("중고 시세 보기 →", key=f"used_{rank}"):
                        st.session_state["prefill_model"] = used_fams[fam]
                        st.switch_page("views/price_check.py")
                elif isinstance(b.get("link"), str) and b["link"].startswith("http"):
                    c2.link_button("상세 스펙 보기", b["link"])
        if (top["cc"] > 125).any():
            core.insight("국내에서 125cc를 넘는 이륜차를 타려면 2종 소형 면허가 필요합니다. 입문자라면 면허 취득 계획도 함께 세우세요.")

    with st.expander("추천 방법 보기"):
        st.markdown(
            f"""
    - 9개 응답을 4개 성향 축(경력·용도·성향·차체)의 0~100점으로 바꾸고, 50점을 기준으로 유형 코드를 정합니다.
    - 경력·성향·용도 점수로 **목표 배기량**(100~1,200cc, 낮은 점수일수록 소배기량에 더 촘촘하게), 차체 점수로 **목표 무게**(120~250kg)를 계산합니다. 입문자는 400cc 이하를 우선합니다.
    - 신차 스펙 데이터 {len(specs)}개 모델 중 예산 안의 모델을 대상으로 배기량 적합도 40%, 무게 적합도 22%, 연비 13%, 예산 활용도 15%, **국내 인기도**(10%)를 더해 점수를 매깁니다.
- 국내 인기도는 국토교통부 이륜자동차정보에서 현재 운행 중인 차량의 브랜드 점유율로 계산합니다(국내 A/S·부품 수급과 중고 거래가 쉬운 브랜드를 우대). 국내에 정식 판매되지 않는 인도 현지 브랜드는 0점입니다.
    """
        )


if idx < len(QUESTIONS):
    show_question()
else:
    show_result()
