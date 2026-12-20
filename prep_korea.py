"""국내 공공데이터 → 앱용 데이터 만들기.

입력 (공공데이터 원본)
  1) 국토교통부_이륜자동차정보 서울경기 외 : 운행이륜차서울경기외.csv, 폐지이륜차서울경기외.csv (cp949)
  2) 서울특별시 시가표준액(차량) 2026 : 2026년_시가표준액차량.csv (cp949, 이 중 차종='이륜'만 사용)

출력
  data/kr_registrations.parquet : 등록 1대 = 1행 (등록번호 등 개별 차량을 특정하는 정보 제외)
  data/kr_models.csv            : 국내 모델 카탈로그 (브랜드, 모델, 시가표준액 기준가격, 등록 대수, 차급, 배기량)

사용법
  python prep_korea.py 운행.csv 폐지.csv 시가표준액.csv

연결 방법
  등록 데이터의 '원동기형식명'과 시가표준액의 '형식'을 맞춘 뒤, 같은 형식이 여러 모델에 쓰이면
  '차명'이 가장 비슷한 시가표준액 행을 고릅니다. 등록 데이터의 제작자명은 일부가 '*'로 가려져 있어
  시가표준액의 제작사(실명)로 브랜드를 복원합니다.
"""
import difflib
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

COLS = ["관할관청명", "최초등록일", "사용연료명", "차종분류명", "차명", "원동기형식명", "모델연도", "제작자명",
        "폐지등록일", "폐지등록구분명"]

BRAND_FIX = {
    "DUCATI MOTOR HOLDING S.P.A": "Ducati", "디앤에이모터스 (대림오토바이)": "DNA모터스(대림)", "대림자동차공업": "DNA모터스(대림)",
    "대림오토바이": "DNA모터스(대림)", "디엔에이모터스": "DNA모터스(대림)", "KR모터스": "KR모터스(효성)",
    "S&T MOTORS": "KR모터스(효성)", "케이알모터스": "KR모터스(효성)", "PIAGGIO(VESPA)": "Vespa", "이탈로모토": "Vespa",
    "ROYAL ENFIELD MOTORS": "Royal Enfield", "MOTOGUZZI": "Moto Guzzi", "CF MOTO": "CFMOTO", "CFMOTO": "CFMOTO",
    "모토스타코리아": "SYM", "모토스타": "SYM", "SUPERSOCO": "Super Soco", "INIDIAN": "Indian", "INDIAN": "Indian",
    "HARLEY-DAVIDSON": "Harley-Davidson", "MV AGUSTA": "MV Agusta", "외국산기타": "기타", "스즈키씨엠씨": "Suzuki",
    "VOGE (유로모토코리아)": "VOGE", "KYMCO": "KYMCO", "AEON": "AEON", "SCOMADI(HANWAY)": "Scomadi", "ARIIC (KEEWAY)": "Keeway",
}

# 가려진 제작자명(예: 혼*코리아) → 브랜드 : 시가표준액과 연결되지 않은 5%에만 사용
MASKED_MAKER = [
    (r"혼.코리아", "Honda"), (r"한국모터트레이딩", "Yamaha"), (r"케.알모터스", "KR모터스(효성)"), (r"모.스타코리아", "SYM"),
    (r"디.에이모터스", "DNA모터스(대림)"), (r"스즈키씨엠씨", "Suzuki"), (r"비.더블유코리아", "BMW"), (r"다빈월드", "Haojue"),
    (r"이.로모토", "Vespa"), (r"바이크코리아", "KYMCO"), (r"기흥모터스|한강모터스", "Harley-Davidson"), (r"대.기계공업", "Kawasaki"),
    (r"모토로싸", "Ducati"), (r"닷.테이션", "Gogoro"), (r"인에이블", "NIU"), (r"핸디라이프", "Super Soco"),
]

# 모델 코드 → 시판명 (확실한 것만)
FRIENDLY = [
    (r"^WW125|^PCX ?125|^PCX$|^PCX NEW", "PCX 125"), (r"^WW150|^PCX ?150", "PCX 150"), (r"^NBC110|^NBC ?110|SUPER ?CUB", "Super Cub 110"),
    (r"^NSS350", "Forza 350"), (r"^NSS300", "Forza 300"), (r"^NSS125", "Forza 125"), (r"^GPD125|^NMAX", "NMAX 125"),
    (r"^GPD155", "NMAX 155"), (r"^CZD300|^XMAX", "XMAX 300"), (r"^XP5[036]0|TMAX", "TMAX"), (r"^GTS125", "GTS 125"),
    (r"^JOYMAX", "Joymax"), (r"^BEAVER", "Beaver 125"), (r"^MEGAJET", "Megajet"), (r"^GRANTUS", "Grantus"),
    (r"^UU125", "Address 125"), (r"^CA110", "시티에이스 110"), (r"^CB115", "CB115"), (r"^SCR ?110", "SCR110"),
    (r"^NSC110|^DIO ?110", "Dio 110"), (r"^MW110|^BENLY", "Benly 110"), (r"^ADV ?(\d+)", r"ADV \1"),
]

SIZE_CC = {"경형": 50, "소형": 100, "중형": 125, "대형": 600}
# 모델명에 배기량 숫자가 없는 인기 대형 모델의 실제 배기량
CC_FIX = {"YZF-R3": 321, "YZF-R3A": 321, "MT-03": 321, "TMAX": 560, "YZF-R1": 998, "YZF-R1M": 998, "YZF-R6": 599,
          "MT07": 689, "MT09A": 890, "METEOR": 349}


def norm_key(s) -> str:
    return re.sub(r"[\s\-_.]", "", str(s).upper())


def norm_brand(s) -> str:
    s = str(s).strip()
    if s in BRAND_FIX:
        return BRAND_FIX[s]
    if re.fullmatch(r"[A-Z0-9 &.\-]+", s):
        return s if len(s) <= 4 else s.title()
    return s


def friendly(name: str) -> str:
    n = str(name).upper().strip()
    for pat, label in FRIENDLY:
        if re.search(pat, n):
            return re.sub(pat, label, n) if "\\1" in label else label
    clean = re.sub(r"^(HARLEY-DAVIDSON|BMW|HONDA|YAMAHA|KAWASAKI|SUZUKI|DUCATI|KTM|TRIUMPH)\s+", "", str(name).strip(), flags=re.I)
    return clean


def parse_cc(*names) -> float:
    for nm in names:
        for m in re.finditer(r"(?<!\d)(\d{2,4})(?!\d)", str(nm)):
            v = int(m.group(1))
            if 49 <= v <= 1900:
                return float(v)
    return np.nan


def ym(s: pd.Series) -> pd.Series:
    d = pd.to_datetime(s, format="%Y-%m", errors="coerce")
    return (d.dt.year * 12 + d.dt.month - 1).astype("Int32")


def main(active_csv, dereg_csv, siga_csv):
    a = pd.read_csv(active_csv, encoding="cp949", usecols=COLS, dtype=str, encoding_errors="replace")
    d = pd.read_csv(dereg_csv, encoding="cp949", usecols=COLS, dtype=str, encoding_errors="replace")
    b = pd.concat([a.assign(active=True), d.assign(active=False)], ignore_index=True)

    s = pd.read_csv(siga_csv, encoding="cp949")
    s = s[s["차종"] == "이륜"].copy()
    s["price"] = pd.to_numeric(s["기준가격"].astype(str).str.replace(",", "").str.strip(), errors="coerce") * 1000
    s["key"] = s["형식"].map(norm_key)
    s["brand"] = s["제작사"].map(norm_brand)
    s = s.dropna(subset=["price"])

    # (원동기형식, 차명) 쌍마다 가장 비슷한 시가표준액 행 찾기
    b["key"] = b["원동기형식명"].map(norm_key)
    pairs = b[["key", "차명"]].drop_duplicates()
    by_key = {k: g for k, g in s.groupby("key")}
    rows = []
    for k, nm in pairs.itertuples(index=False):
        g = by_key.get(k)
        if g is None:
            rows.append((k, nm, np.nan, None, None))
            continue
        target = norm_key(nm)
        scores = [difflib.SequenceMatcher(None, target, norm_key(x)).ratio() for x in g["차명"]]
        best = g.iloc[int(np.argmax(scores))]
        rows.append((k, nm, best["price"], best["brand"], best["차명"]))
    match = pd.DataFrame(rows, columns=["key", "차명", "base_price", "brand_siga", "siga_name"])
    b = b.merge(match, on=["key", "차명"], how="left")

    masked = b["제작자명"].fillna("")
    fallback = masked.map(lambda m: next((br for pat, br in MASKED_MAKER if re.search(pat, m)), "기타"))
    b["brand"] = b["brand_siga"].fillna(fallback)
    b["model"] = [friendly(n) for n in b["차명"]]

    sido = b["관할관청명"].str.split().str[0]
    sido = sido.replace({"강원도": "강원특별자치도", "전라북도": "전북특별자치도", "전라남도": "전남·광주",
                         "광주광역시": "전남·광주", "전남광주통합특별시": "전남·광주"})
    out = pd.DataFrame({
        "sido": sido.astype("category"),
        "sgg": b["관할관청명"].str.split().str[1:].str.join(" ").astype("category"),
        "reg_m": ym(b["최초등록일"]),
        "dereg_m": ym(b["폐지등록일"]),
        "dereg_reason": b["폐지등록구분명"].astype("category"),
        "fuel": b["사용연료명"].astype("category"),
        "size_class": b["차종분류명"].astype("category"),
        "brand": b["brand"].astype("category"),
        "model": b["model"].astype("category"),
        "model_year": pd.to_numeric(b["모델연도"], errors="coerce").astype("Int16"),
        "active": b["active"].values,
        "base_price": b["base_price"].astype("float32"),
    })
    out.loc[(out["model_year"] < 1980) | (out["model_year"] > 2027), "model_year"] = pd.NA
    out = out.dropna(subset=["reg_m"])
    Path("data").mkdir(exist_ok=True)
    out.to_parquet("data/kr_registrations.parquet", index=False)

    # 국내 모델 카탈로그
    cat = (out.assign(cc=[parse_cc(m) for m in out["model"].astype(str)])
           .groupby(["brand", "model"], observed=True)
           .agg(base_price=("base_price", "median"), registrations=("active", "size"), active=("active", "sum"),
                size_class=("size_class", lambda x: x.mode().iloc[0] if len(x.mode()) else None),
                cc=("cc", "median"), model_year_min=("model_year", "min"), model_year_max=("model_year", "max"))
           .reset_index())
    cat["cc"] = cat["cc"].fillna(cat["model"].map(CC_FIX))
    cat["cc_known"] = cat["cc"].notna()
    cat["cc"] = cat["cc"].fillna(cat["size_class"].map(SIZE_CC))
    cat = cat.dropna(subset=["base_price"])
    cat = cat[(cat["registrations"] >= 20) & (cat["brand"] != "기타")].sort_values("registrations", ascending=False)
    cat.to_csv("data/kr_models.csv", index=False, encoding="utf-8-sig")

    print(f"등록 {len(out):,}행 저장 · 시가표준액 연결 {out['base_price'].notna().mean()*100:.1f}% · "
          f"브랜드 미분류 {(out['brand'] == '기타').mean()*100:.1f}% · 모델 카탈로그 {len(cat):,}개")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
