"""BikeFit 공통 모듈: 데이터 정제, 모델 학습, 화면 스타일, 공용 위젯."""
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PASSWORD = "kmis"
BASE = Path(__file__).parent
USED_PATH = BASE / "data" / "used_bikes.csv"
SPEC_PATH = BASE / "data" / "bike_specs.csv"
KR_REG_PATH = BASE / "data" / "kr_registrations.parquet"
KR_MODEL_PATH = BASE / "data" / "kr_models.csv"

USED_SOURCE = "https://www.kaggle.com/datasets/saisaathvik/used-bikes-prices-in-india"
SPEC_SOURCE = "https://www.kaggle.com/datasets/rajeshrampure/motorbikes-in-indian-market-2022"
KR_REG_SOURCE = "https://www.data.go.kr/data/15152251/fileData.do"
SIGA_SOURCE = "https://data.seoul.go.kr/dataList/OA-22864/S/1/datasetView.do"

# 두 단어로 된 브랜드명
MULTI_WORD_BRANDS = [
    "royal enfield", "hero honda", "harley davidson", "harley-davidson",
    "um renegade", "benelli imperiale", "jawa perak", "revolt motors",
    "ather energy", "okinawa praise", "bmw g", "moto guzzi", "mv agusta", "moto morini",
]
BRAND_ALIASES = {"Activa": "Honda"}

FEATURE_LABELS = {
    "age": "경과 연수",
    "log_km": "주행거리",
    "owner_n": "소유주 수",
    "engine_cc": "배기량",
    "brand_g": "브랜드",
    "family_g": "모델 계열",
    "city_g": "판매 도시",
}
NUM_FEATURES = ["age", "log_km", "owner_n", "engine_cc"]
CAT_FEATURES = ["brand_g", "family_g", "city_g"]
OWNER_MAP = {"first": 1, "second": 2, "third": 3, "fourth": 4}


# ---------------------------------------------------------------- 텍스트 파싱
def extract_brand(name: str) -> str:
    s = str(name).strip()
    low = s.lower()
    for b in MULTI_WORD_BRANDS:
        if low.startswith(b):
            brand = s[: len(b)]
            if b.startswith("harley"):
                return "Harley-Davidson"
            if b in ("bmw g",):
                return "BMW"
            return brand.title() if brand.islower() else brand
    first = s.split()[0] if s.split() else "Unknown"
    first = first.upper() if len(first) <= 3 else first.title()
    return BRAND_ALIASES.get(first, first)


def extract_family(name: str, brand: str) -> str:
    """브랜드 + 다음 단어로 모델 계열 생성 (예: Bajaj Pulsar 150cc → Bajaj Pulsar)."""
    name = str(name)
    rest = name[len(brand):] if name.lower().startswith(brand.lower()) else " ".join(name.split()[1:])
    words = re.sub(r"\[.*?\]", "", rest).split()
    return f"{brand} {words[0]}".strip() if words else brand


def parse_owner(s) -> float:
    low = str(s).lower()
    for k, v in OWNER_MAP.items():
        if k in low:
            return float(v)
    m = re.search(r"\d+", low)
    return float(m.group()) if m else 1.0


def first_number(s) -> float:
    if pd.isna(s):
        return np.nan
    if isinstance(s, (int, float, np.number)):
        return float(s)
    m = re.search(r"\d+(?:\.\d+)?", str(s).replace(",", ""))
    return float(m.group()) if m else np.nan


# ---------------------------------------------------------------- 데이터 정제
USED_REQUIRED = {"bike_name", "price", "kms_driven", "owner", "age", "power"}


def clean_used(raw: pd.DataFrame) -> pd.DataFrame:
    """droom.in 중고 매물(Kaggle Used Bikes Prices in India) 형식 정제."""
    df = raw.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    missing = USED_REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"필수 열이 없습니다: {', '.join(sorted(missing))}")
    df = df.drop_duplicates()  # 원본의 완전 중복 행 제거 (32,648 → 7,324)
    out = pd.DataFrame({
        "name": df["bike_name"].astype(str).str.strip(),
        "selling_price": df["price"].map(first_number),
        "km_driven": df["kms_driven"].map(first_number),
        "age": df["age"].map(first_number),
        "engine_cc": df["power"].map(first_number),
        "owner": df["owner"].astype(str).str.strip(),
        "city": df["city"].astype(str).str.strip().str.title() if "city" in df else "Unknown",
    })
    out["brand"] = df["brand"].astype(str).str.strip() if "brand" in df else out["name"].map(extract_brand)
    out = out.dropna(subset=["selling_price", "km_driven", "age"])
    # 이상치 정리: 30년 넘은 빈티지, 비정상 주행거리 제외
    out = out[(out["selling_price"] > 0) & (out["age"].between(1, 25)) & (out["km_driven"].between(0, 200000))]
    out["owner_n"] = out["owner"].map(parse_owner).clip(1, 4)
    out["family"] = [extract_family(n, b) for n, b in zip(out["name"], out["brand"])]
    out["age"] = out["age"].astype(int)
    return out.reset_index(drop=True)


def clean_specs(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    df = df.loc[:, [c for c in df.columns if not c.startswith("unnamed")]]

    def find(*keys):
        for c in df.columns:
            if any(k in c for k in keys):
                return c
        return None

    name_c = find("model", "name")
    link_c = find("link", "url")
    out = pd.DataFrame({
        "model_name": df[name_c].astype(str).str.strip() if name_c else "",
        "price": df[find("price")].map(first_number) if find("price") else np.nan,
        "cc": df[find("cc", "engine", "displacement")].map(first_number) if find("cc", "engine", "displacement") else np.nan,
        "mileage": df[find("mileage", "kmpl")].map(first_number) if find("mileage", "kmpl") else np.nan,
        "weight": df[find("weight")].map(first_number) if find("weight") else np.nan,
        "link": df[link_c].astype(str) if link_c else "",
    })
    out = out.dropna(subset=["price", "cc"])
    out = out[(out["cc"] >= 50) & (out["cc"] <= 2500) & (out["price"] > 0)]
    out["brand"] = out["model_name"].map(extract_brand)
    for c in ["mileage", "weight"]:
        out[c] = out[c].fillna(out.groupby(pd.cut(out["cc"], [0, 125, 200, 400, 800, 3000]), observed=False)[c].transform("median"))
        out[c] = out[c].fillna(out[c].median())
    return out.drop_duplicates(subset=["model_name"]).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def _read_default(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def _read_upload(content: bytes, filename: str) -> pd.DataFrame:
    if filename.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(content))
    return pd.read_csv(io.BytesIO(content))


@st.cache_data(show_spinner=False)
def _clean_used_cached(raw: pd.DataFrame) -> pd.DataFrame:
    return clean_used(raw)


def get_used() -> pd.DataFrame:
    raw = st.session_state.get("used_upload_raw")
    if raw is None:
        raw = _read_default(str(USED_PATH))
    return _clean_used_cached(raw)


@st.cache_data(show_spinner=False)
def get_specs() -> pd.DataFrame:
    return clean_specs(_read_default(str(SPEC_PATH)))


@st.cache_data(show_spinner="국내 이륜차 등록 데이터를 불러오는 중...")
def get_kr() -> pd.DataFrame:
    """국토교통부 이륜자동차정보(서울·경기 제외 전국, 2013~) — prep_korea.py로 가공."""
    k = pd.read_parquet(KR_REG_PATH)
    k["reg_year"] = (k["reg_m"] // 12).astype("Int16")
    return k


def kr_cutoff_m(k: pd.DataFrame) -> int:
    return int(max(k["reg_m"].max(), k["dereg_m"].max()))


def m_to_str(m: int) -> str:
    return f"{m // 12}-{m % 12 + 1:02d}"


@st.cache_data(show_spinner=False)
def kr_models() -> pd.DataFrame:
    return pd.read_csv(KR_MODEL_PATH)


@st.cache_data(show_spinner=False)
def kr_brand_share() -> dict:
    """현재 운행 중(폐지 안 된) 차량 기준 브랜드 점유율."""
    k = get_kr()
    s = k.loc[k["active"] & (k["brand"] != "기타"), "brand"].value_counts(normalize=True)
    return {str(b).lower(): v for b, v in s.items()}


# 지방세 시가표준액: 이륜자동차 경과연수별 잔가율 (행정안전부, 2026년 시가표준액표)
GOV_RESIDUAL = [0.717, 0.562, 0.455, 0.316, 0.215, 0.147, 0.10]
KR_REF_YEAR = 2026
MARKET_ANCHOR_2Y = 0.88  # 출고 2년 차 시장 잔존율 가정 (인도 두 데이터셋의 신차가 대비 비율 0.94·0.82의 평균)


def gov_rate(age: int) -> float:
    """경과연수 0 = 1년 미만. 6년 이상은 0.10으로 동일."""
    return GOV_RESIDUAL[min(max(int(age), 0), 6)]


@st.cache_resource(show_spinner=False)
def fit_hedonic(df: pd.DataFrame) -> dict:
    """헤도닉 가격 모형: log(가격) = 모델 계열 고정효과 + 연간 감가 × 경과 연수 + 주행거리 + 소유주 수.

    같은 모델 계열끼리 비교하므로 브랜드·모델 차이는 빠지고 '상태에 따른 가격 비율'만 남습니다.
    260cc 초과는 인도 특유의 고잔존 모델(로열엔필드 등) 영향이 커서 260cc 이하 매물로만 추정합니다.
    """
    from scipy import sparse
    from sklearn.model_selection import cross_val_predict as cvp
    d = df[df["engine_cc"] <= 260].reset_index(drop=True)
    fc = d["family"].value_counts()
    fam = np.where(d["family"].map(fc) >= 3, d["family"], "B:" + d["brand"]).reshape(-1, 1)
    num = np.c_[d["age"], np.log1p(d["km_driven"]), d["owner_n"] - 1]
    oh = OneHotEncoder(handle_unknown="ignore").fit(fam)
    X = sparse.hstack([sparse.csr_matrix(num), oh.transform(fam)]).tocsr()
    y = np.log(d["selling_price"].values)
    coef = Ridge(alpha=1.0).fit(X, y).coef_[:3]
    resid = y - cvp(Ridge(alpha=1.0), X, y, cv=KFold(5, shuffle=True, random_state=42))
    kmy = float((d["km_driven"] / d["age"].clip(lower=1)).median())
    return {"c_age": float(coef[0]), "c_km": float(coef[1]), "c_owner": float(coef[2]),
            "q10": float(np.quantile(resid, 0.1)), "q90": float(np.quantile(resid, 0.9)),
            "kmy": kmy, "n": len(d), "mape": float(np.mean(np.abs(np.expm1(-resid))) * 100)}


def market_ratio(h: dict, age: int, km: float, owner: int, anchor: float = MARKET_ANCHOR_2Y):
    """국내 기준가격 대비 시장 잔존율 (중앙값, 하한, 상한).

    연식 효과: 2년 차 = anchor, 이후 매년 exp(c_age)배. 1년 미만 0.95, 1년 차는 그 사이.
    주행거리 효과: 같은 연식 평균 주행거리 대비 exp(c_km × log 비율), 0.8~1.1배로 제한.
    소유주 효과: 1명 늘 때마다 exp(c_owner)배.
    """
    if age >= 2:
        r_age = anchor * np.exp(h["c_age"] * (age - 2))
    elif age == 1:
        r_age = (0.95 + anchor) / 2
    else:
        r_age = 0.95
    typical = h["kmy"] * max(age, 0.5)
    km_eff = float(np.clip(np.exp(h["c_km"] * (np.log1p(km) - np.log1p(typical))), 0.8, 1.1))
    own_eff = float(np.exp(h["c_owner"] * (owner - 1)))
    r = min(r_age * km_eff * own_eff, 0.97)
    return r, r * np.exp(h["q10"]), min(r * np.exp(h["q90"]), 1.05)


def won(v: float) -> str:
    if v is None or pd.isna(v):
        return "-"
    return f"{v/10000:,.0f}만 원" if v >= 10000 else f"{v:,.0f}원"


def km_survival(durations: np.ndarray, events: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """카플란-마이어 생존곡선: 아직 폐지되지 않은 차량(중도절단)까지 반영한 '등록 유지 확률'."""
    order = np.argsort(durations)
    d, e = durations[order], events[order]
    times = np.unique(d[e == 1])
    s = 1.0
    at_risk = len(d)
    idx = 0
    out_t, out_s = [0.0], [1.0]
    for t in times:
        while idx < len(d) and d[idx] < t:
            at_risk -= 1
            idx += 1
        deaths = np.sum((d == t) & (e == 1))
        if at_risk > 0:
            s *= 1 - deaths / at_risk
        out_t.append(t)
        out_s.append(s)
    out_t, out_s = np.array(out_t), np.array(out_s)
    pos = np.searchsorted(out_t, grid, side="right") - 1
    return out_s[np.clip(pos, 0, len(out_s) - 1)]


# ---------------------------------------------------------------- 모델링
def make_X(df: pd.DataFrame, groups: dict) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    X["age"] = df["age"].astype(float)
    X["log_km"] = np.log1p(df["km_driven"].astype(float))
    X["owner_n"] = df["owner_n"].astype(float)
    X["engine_cc"] = df["engine_cc"].astype(float)
    X["brand_g"] = np.where(df["brand"].isin(groups["brands"]), df["brand"], "Other")
    X["family_g"] = np.where(df["family"].isin(groups["families"]), df["family"], "Other")
    X["city_g"] = np.where(df["city"].isin(groups["cities"]), df["city"], "Other")
    return X


def make_groups(df: pd.DataFrame) -> dict:
    def keep(col, n):
        c = df[col].value_counts()
        return sorted(c[c >= n].index.tolist())
    return {"brands": keep("brand", 5), "families": keep("family", 5), "cities": keep("city", 40)}


def _preprocessor(scale: bool):
    num_steps = [("imp", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("sc", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
    ])


def build_models(params: dict, seed: int) -> dict:
    return {
        "Linear Regression (Ridge)": Pipeline([("pre", _preprocessor(True)), ("m", Ridge(alpha=1.0))]),
        "Random Forest": Pipeline([("pre", _preprocessor(False)), ("m", RandomForestRegressor(
            n_estimators=params["rf_trees"], max_depth=params["rf_depth"] or None,
            min_samples_leaf=2, random_state=seed, n_jobs=-1))]),
        "Gradient Boosting": Pipeline([("pre", _preprocessor(False)), ("m", HistGradientBoostingRegressor(
            learning_rate=params["gb_lr"], max_iter=params["gb_iter"], random_state=seed))]),
    }


DEFAULT_PARAMS = {"rf_trees": 300, "rf_depth": 0, "gb_lr": 0.05, "gb_iter": 300, "test_size": 0.2, "seed": 42}


@st.cache_resource(show_spinner="AI 시세 모델을 학습하는 중입니다...")
def train_all(df: pd.DataFrame, params_items: tuple) -> dict:
    params = dict(params_items)
    seed = params["seed"]
    groups = make_groups(df)
    X = make_X(df, groups)
    y = np.log(df["selling_price"].astype(float))
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=params["test_size"], random_state=seed)

    models = build_models(params, seed)
    rows, test_preds = [], {}
    for name, pipe in models.items():
        pipe.fit(X_tr, y_tr)
        p = np.exp(pipe.predict(X_te))
        actual = np.exp(y_te)
        test_preds[name] = p
        rows.append({
            "모델": name,
            "R²": r2_score(actual, p),
            "MAE": mean_absolute_error(actual, p),
            "MAPE(%)": float(np.mean(np.abs(p - actual) / actual) * 100),
            "오차 10% 이내 비율(%)": float(np.mean(np.abs(p - actual) / actual <= 0.10) * 100),
        })
    metrics = pd.DataFrame(rows).sort_values("MAPE(%)").reset_index(drop=True)
    best = metrics.iloc[0]["모델"]

    # 최종 서비스 모델: 최고 모델을 전체 데이터로 재학습 + 가격 범위용 분위수 모델
    final = build_models(params, seed)[best].fit(X, y)
    q_models = {}
    for q in (0.1, 0.9):
        q_models[q] = Pipeline([("pre", _preprocessor(False)), ("m", HistGradientBoostingRegressor(
            loss="quantile", quantile=q, learning_rate=0.05, max_iter=300, random_state=seed))]).fit(X, y)

    # 변수 중요도 (테스트셋 순열 중요도)
    pi = permutation_importance(models[best], X_te, y_te, n_repeats=5, random_state=seed, scoring="r2")
    importance = pd.DataFrame({
        "변수": [FEATURE_LABELS[c] for c in X.columns],
        "중요도": pi.importances_mean,
    }).sort_values("중요도", ascending=True)

    # 저평가 매물 탐지용 교차검증 예측값 (자기 자신을 보지 않은 예측)
    oof = np.exp(cross_val_predict(build_models(params, seed)[best], X, y,
                                   cv=KFold(5, shuffle=True, random_state=seed)))

    return {
        "metrics": metrics, "best": best, "final": final, "q_models": q_models,
        "groups": groups, "importance": importance, "oof": oof,
        "test_actual": np.exp(y_te.values), "test_preds": test_preds,
        "n_train": len(X_tr), "n_test": len(X_te),
    }


def get_model_bundle() -> dict:
    params = st.session_state.get("model_params", DEFAULT_PARAMS)
    bundle = train_all(get_used(), tuple(sorted(params.items())))
    st.session_state["step_model"] = True
    return bundle


def predict(bundle: dict, rows: pd.DataFrame):
    X = make_X(rows, bundle["groups"])
    mid = np.exp(bundle["final"].predict(X))
    lo = np.exp(bundle["q_models"][0.1].predict(X))
    hi = np.exp(bundle["q_models"][0.9].predict(X))
    lo = np.minimum(lo, mid * 0.97)
    hi = np.maximum(hi, mid * 1.03)
    return mid, lo, hi


# ---------------------------------------------------------------- 통화 표시
def currency() -> str:
    return st.session_state.get("currency", "KRW")


def krw_rate() -> float:
    return float(st.session_state.get("krw_rate", 16.0))


def to_display(inr: float) -> float:
    return inr * krw_rate() if currency() == "KRW" else inr


def from_display(v: float) -> float:
    return v / krw_rate() if currency() == "KRW" else v


def money(inr: float) -> str:
    if inr is None or pd.isna(inr):
        return "-"
    if currency() == "KRW":
        won = inr * krw_rate()
        return f"{won/10000:,.0f}만 원" if won >= 10000 else f"{won:,.0f}원"
    return f"₹{inr:,.0f}"


def money_unit() -> str:
    return "원" if currency() == "KRW" else "₹"


# ---------------------------------------------------------------- 화면 스타일
# ---------------------------------------------------------------- 디자인 시스템
# 아스팔트 잉크 + 석유 블루(데이터) + 중앙선 앰버(이 매물·핵심 강조 한 곳) / 글꼴은 Pretendard 하나
INK, SLATE, LINE, SURFACE = "#16202C", "#5B6676", "#E3E6EB", "#F6F7F9"
BLUE, BLUE_SOFT, AMBER = "#1F4E8C", "#9DB4D6", "#F0A202"
GOOD, BAD = "#2E8B57", "#C44536"

import plotly.graph_objects as _go  # noqa: E402
import plotly.io as _pio  # noqa: E402

_pio.templates["bikefit"] = _go.layout.Template(layout=dict(
    font=dict(family="Pretendard, 'Apple SD Gothic Neo', 'Malgun Gothic', sans-serif", size=13, color=INK),
    colorway=[BLUE, BLUE_SOFT, AMBER, GOOD, BAD, "#8A94A6", "#4F7CBF", "#C9D3E3"],
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    xaxis=dict(gridcolor="#EEF0F3", linecolor=LINE, zerolinecolor=LINE, tickfont=dict(color=SLATE), title_font=dict(color=SLATE)),
    yaxis=dict(gridcolor="#EEF0F3", linecolor=LINE, zerolinecolor=LINE, tickfont=dict(color=SLATE), title_font=dict(color=SLATE)),
    legend=dict(font=dict(color=SLATE), bgcolor="rgba(0,0,0,0)"),
    title=dict(font=dict(size=15, color=INK), x=0, xanchor="left"),
    hoverlabel=dict(bgcolor="white", bordercolor=LINE, font=dict(color=INK)),
))
_pio.templates.default = "plotly_white+bikefit"

CSS = """
<style>
@font-face { font-family: "Pretendard Variable"; font-weight: 45 920; font-style: normal; font-display: swap;
  src: url('app/static/PretendardVariable.woff2') format('woff2-variations'),
       url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/variable/woff2/PretendardVariable.woff2') format('woff2-variations'); }
:root { --ink:#16202C; --slate:#5B6676; --line:#E3E6EB; --surface:#F6F7F9; --blue:#1F4E8C; --amber:#F0A202; }
html, body, .stApp, .stApp *:not([data-testid="stIconMaterial"]):not([class*="material"]):not(code):not(pre) {
  font-family: Pretendard, "Pretendard Variable", "Apple SD Gothic Neo", "Malgun Gothic", sans-serif !important;
  font-feature-settings: "tnum";
}
.stApp { color: var(--ink); }
.block-container { padding-top: 2.4rem; max-width: 1180px; }
.stApp p, .stApp li { font-size: 15.5px; line-height: 1.7; }
.stApp h1 { font-size: 30px; font-weight: 750; letter-spacing: -0.02em; margin-bottom: .2rem; }
.stApp h3 { font-size: 21px; font-weight: 700; letter-spacing: -0.01em; }
.stApp h4 { font-size: 18px; font-weight: 700; letter-spacing: -0.01em; margin-top: 1.6rem; }
.stApp h5 { font-size: 16px; font-weight: 700; }
[data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] p { color: var(--slate); font-size: 13.5px; line-height: 1.6; }

/* 페이지 머리말: 제목 + 한 줄 설명 + 도로 중앙선 */
.page-head { margin: 0 0 1.6rem 0; }
.page-head h1 { margin: 0; padding: 0; }
.page-head p { color: var(--slate); max-width: 68ch; margin: .45rem 0 0 0; }
.lane { height: 4px; margin: 1.1rem 0 0 0; width: 160px;
        background: repeating-linear-gradient(90deg, var(--amber) 0 22px, transparent 22px 34px); }

/* 홈 첫 화면: 밤 도로 같은 짙은 남색 띠 + 노란 중앙선 */
.hero { position: relative; overflow: hidden; border-radius: 16px; padding: 38px 40px 34px; margin: 0 0 1.6rem 0;
        background: linear-gradient(160deg, #1B2B44 0%, #0F1A2B 100%); color: #fff; }
.hero:before { content: ""; position: absolute; right: -40px; top: 0; bottom: 0; width: 340px;
        background: repeating-linear-gradient(115deg, rgba(255,255,255,.035) 0 18px, transparent 18px 36px); }
.hero-title { position: relative; font-size: 48px; font-weight: 800; letter-spacing: -0.035em; line-height: 1.05; color: #fff; }
.hero-title small { font-size: 18px; font-weight: 600; color: #F0A202; letter-spacing: 0; margin-left: .7rem; }
.hero-sub { position: relative; font-size: 18px; color: #C9D3E3; max-width: 52ch; margin-top: .9rem; line-height: 1.6; }
.hero .lane { position: relative; width: 240px; margin-top: 1.4rem; }

/* 지표 */
[data-testid="stMetric"] { background: #F3F6FB; border: 1px solid #E1E8F2; border-left: 4px solid var(--blue); border-radius: 10px; padding: 14px 16px 12px; }
[data-testid="stMetricLabel"] p { font-size: 13px !important; color: var(--slate) !important; white-space: normal !important; line-height: 1.35 !important; }
[data-testid="stMetricLabel"] div { white-space: normal !important; overflow: visible !important; }
[data-testid="stMetricValue"] { font-size: 25px !important; font-weight: 700 !important; letter-spacing: -0.02em; color: var(--ink); }
[data-testid="stMetricValue"] div { overflow: visible !important; text-overflow: clip !important; font-size: 26px !important; font-weight: 700 !important; }

/* 탭: 밑줄형 */
.stTabs [data-baseweb="tab-list"] { gap: 1.6rem; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] { padding: 10px 0; height: auto; background: transparent; }
.stTabs [data-baseweb="tab"] p { font-size: 15px; font-weight: 600; color: var(--slate); }
.stTabs [aria-selected="true"] p { color: var(--ink); }
.stTabs [data-baseweb="tab-highlight"] { background-color: var(--ink); height: 2px; }
.stTabs [data-baseweb="tab-panel"] { padding-top: 1.2rem; }

/* 핵심 해석 한 줄 */
.insight { border-left: 3px solid var(--amber); background: #FFFBF2; padding: 12px 16px; margin: .6rem 0 1rem 0;
           border-radius: 0 8px 8px 0; font-size: 15px; line-height: 1.65; color: #2C3846; }
.insight b { color: var(--ink); }

/* 판정 */
.verdict { border-radius: 10px; padding: 16px 20px; margin: 2px 0 14px 0; border: 1px solid var(--line); background: #fff; }
.v-good { background: #EEF8F2; } .v-fair { background: #EEF3FA; } .v-bad { background: #FBEFEE; } .v-none { background: #F6F7F9; }
.verdict h3 { margin: 0 0 4px 0; font-size: 20px; display: flex; align-items: center; gap: 10px; }
.verdict .dot { width: 12px; height: 12px; border-radius: 50%; display: inline-block; margin-right: 10px; flex: none; }
.v-good .dot { background: #2E8B57; } .v-fair .dot { background: #1F4E8C; } .v-bad .dot { background: #C44536; } .v-none .dot { background: #B7BEC8; }
.v-good { border-left: 4px solid #2E8B57; } .v-fair { border-left: 4px solid #1F4E8C; }
.v-bad { border-left: 4px solid #C44536; } .v-none { border-left: 4px solid #B7BEC8; }

/* 기능 소개 */
.card { border-top: 3px solid var(--blue); padding: 14px 2px 6px 2px; height: 100%; }
.card.c2 { border-top-color: var(--amber); } .card.c3 { border-top-color: #2E8B57; }
.card h4 { margin: 0 0 .35rem 0 !important; font-size: 17px !important; }
.card p { color: #3B4756; font-size: 14.5px !important; margin: 0; line-height: 1.6; }
.flow { display: flex; gap: 0; margin: .4rem 0 1rem 0; border: 1px solid var(--line); border-radius: 10px; overflow: hidden; }
.flow div { flex: 1; padding: 12px 14px; border-right: 1px solid var(--line); background: #F3F6FB; }
.flow div:last-child { border-right: 0; }
.flow b { display: block; font-size: 14.5px; color: var(--ink); margin-bottom: 2px; }
.flow span { font-size: 13px; color: var(--slate); line-height: 1.5; display: block; }

/* 라이더 유형 */
.typecode { font-size: 52px; font-weight: 800; letter-spacing: .08em; color: var(--ink); line-height: 1; }
.typecode + p, .typename { font-size: 20px; font-weight: 700; }
.dimrow { display:flex; align-items:center; gap:10px; margin:9px 0; font-size:14px; }
.dimbar { flex:1; height:10px; background:#EEF0F3; border-radius:5px; position:relative; overflow:hidden; }
.dimfill { position:absolute; top:0; height:100%; background: var(--blue); border-radius:5px; }
.dimlab { width:92px; color: var(--slate); } .dimlab.r { text-align:right; }
.step { color: var(--slate); font-size: 13px; font-weight: 600; }

/* 사이드바·입력 */
/* 사이드바: 짙은 남색 */
[data-testid="stSidebar"] { background: #14243A; border-right: 0; }
[data-testid="stSidebar"] p, [data-testid="stSidebar"] li { font-size: 14px; }
[data-testid="stSidebar"] *:not(input):not(svg):not(path) { color: #D5DDE8; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: #8FA0B8 !important; }
[data-testid="stSidebarNav"] a { border-radius: 8px; }
[data-testid="stSidebarNav"] a:hover { background: rgba(255,255,255,.06); }
[data-testid="stSidebarNav"] a[aria-current="page"] { background: rgba(240,162,2,.16); }
[data-testid="stSidebarNav"] a[aria-current="page"] span { color: #FFFFFF !important; font-weight: 700; }
[data-testid="stSidebarNavSeparator"] { border-color: rgba(255,255,255,.12) !important; }
[data-testid="stSidebar"] header span, [data-testid="stSidebarNav"] header span { color: #8FA0B8 !important; }
[data-testid="stSidebar"] [data-testid="stExpander"] details { border-color: rgba(255,255,255,.14); background: rgba(255,255,255,.03); }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.12) !important; }
[data-testid="stSidebar"] [data-testid="stProgress"] div[role="progressbar"] > div > div { background: var(--amber) !important; }
.stButton button[kind="primary"], .stFormSubmitButton button[kind="primary"] { background: var(--blue); border-color: var(--blue); font-weight: 650; color: #fff; }
.stButton button[kind="primary"]:hover { background: #173E71; border-color: #173E71; }
[data-testid="stExpander"] details { border-radius: 10px; border-color: var(--line); }
hr { border-color: var(--line) !important; }
@media (max-width: 640px) { .hero-title { font-size: 34px; } .flow { flex-direction: column; } .flow div { border-right: 0; border-bottom: 1px solid var(--line); } }
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def _md(text: str) -> str:
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)


def insight(text: str):
    """핵심 해석 한 줄 (st.info 대신)."""
    st.markdown(f'<div class="insight">{_md(text)}</div>', unsafe_allow_html=True)


def hero(kicker: str, title: str, accent: str, sub: str):
    st.markdown(
        f'<div class="hero"><div class="hero-title">{title}<small>{accent}</small></div>'
        f'<div class="hero-sub">{sub}</div><div class="lane"></div></div>',
        unsafe_allow_html=True,
    )


def card(title: str, body: str, tone: str = ""):
    st.markdown(f'<div class="card {tone}"><h4>{title}</h4><p>{body}</p></div>', unsafe_allow_html=True)


def flow(steps: list):
    inner = "".join(f"<div><b>{t}</b><span>{d}</span></div>" for t, d in steps)
    st.markdown(f'<div class="flow">{inner}</div>', unsafe_allow_html=True)


def page_header(title: str, role: str):
    st.markdown(f'<div class="page-head"><h1>{title}</h1><p>{role}</p><div class="lane"></div></div>',
                unsafe_allow_html=True)


# ---------------------------------------------------------------- 로그인
def check_password() -> bool:
    if st.session_state.get("auth"):
        return True
    hero("", "BikeFit", "중고 오토바이 AI 시세 코치",
         "비밀번호를 입력하면 서비스를 이용할 수 있습니다.")
    _, mid, _ = st.columns([1, 1.2, 1])
    with mid:
        with st.form("login"):
            pw = st.text_input("비밀번호", type="password", placeholder="비밀번호 입력")
            ok = st.form_submit_button("입장하기", type="primary", width="stretch")
        if ok:
            if pw == PASSWORD:
                st.session_state["auth"] = True
                st.rerun()
            else:
                st.error("비밀번호가 올바르지 않습니다.")
    return False


# ---------------------------------------------------------------- 사이드바
def _currency_controls():
    cur = st.radio("통화", ["원화(KRW)", "인도 루피(₹)"], horizontal=True, label_visibility="collapsed",
                   index=0 if currency() == "KRW" else 1)
    st.session_state["currency"] = "KRW" if cur.startswith("원") else "INR"
    if st.session_state["currency"] == "KRW":
        st.session_state["krw_rate"] = st.number_input(
            "환율 가정 (1루피당 원)", min_value=1.0, max_value=50.0, step=0.5, value=krw_rate(),
            help="해외 매물 데이터는 인도 루피 기준입니다. 환율은 직접 바꿀 수 있는 가정값입니다.")
    st.caption("국내 적정가 판별은 항상 원화로 표시됩니다.")


def sidebar():
    with st.sidebar:

        with st.expander("해외 매물 표시 통화"):
            _currency_controls()


        with st.expander("해외 매물 데이터 바꾸기"):
            st.caption("bike_name, price, kms_driven, owner, age, power (+city, brand) 열이 있는 CSV/XLSX")
            up = st.file_uploader("파일 업로드", type=["csv", "xlsx", "xls"], label_visibility="collapsed")
            if up is not None:
                try:
                    raw = _read_upload(up.getvalue(), up.name)
                    clean_used(raw)  # 형식 검사
                    st.session_state["used_upload_raw"] = raw
                    st.success(f"{len(raw):,}행을 불러왔습니다.")
                except Exception as e:  # noqa: BLE001
                    st.error(f"형식이 맞지 않습니다: {e}")
            if st.session_state.get("used_upload_raw") is not None and st.button("기본 데이터로 되돌리기"):
                st.session_state["used_upload_raw"] = None
                st.rerun()
        st.session_state["step_data"] = True
        st.caption("데이터: 국토교통부 이륜자동차정보, 서울시 시가표준액, Kaggle(droom 매물·신차 스펙)")


def sidebar_progress():
    with st.sidebar:
        st.divider()
        st.markdown("**분석 진행 상태**")
        steps = [
            ("데이터 불러오기", st.session_state.get("step_data", False)),
            ("데이터 탐색", st.session_state.get("step_eda", False)),
            ("AI 모델 학습", st.session_state.get("step_model", False)),
            ("국내 시장 분석", st.session_state.get("step_korea", False)),
            ("국내 적정가 판별", st.session_state.get("step_kr_price", False)),
            ("라이더 성향 진단", st.session_state.get("step_rider", False)),
        ]
        done = sum(d for _, d in steps)
        st.progress(done / len(steps), text=f"{done}/{len(steps)} 단계 완료")
        for label, d in steps:
            st.markdown(f"{'✓' if d else '○'}&nbsp;&nbsp;{label}")



def money_range(lo: float, hi: float) -> str:
    """좁은 칸에 들어가도록 단위를 뺀 범위 (단위는 range_unit()로 표시)."""
    if currency() == "KRW":
        r = krw_rate()
        return f"{lo*r/10000:,.0f}~{hi*r/10000:,.0f}"
    return f"{lo/1000:,.0f}k~{hi/1000:,.0f}k"


def range_unit() -> str:
    return "만 원" if currency() == "KRW" else "₹"
