"""부산광역시 이륜자동차 정보(공공데이터포털 API 원본 CSV) → 앱용 압축 데이터 만들기.

사용법: python prep_busan.py 원본.csv
결과:   data/busan_motorcycles.csv.gz

- 등록번호 등 개별 차량을 특정할 수 있는 정보는 쓰지 않습니다.
- 제조사(수입사)명은 원본에서 일부 글자가 '*'로 가려져 있어, 수입사와 차량명으로 브랜드를 복원합니다.
"""
import re
import sys
from pathlib import Path

import pandas as pd

# 차량명 키워드 → 브랜드 (먼저 적용)
NAME_RULES = [
    (r"HARLEY", "Harley-Davidson"), (r"^BMW|\bBMW\b", "BMW"), (r"ROYAL ENFIELD|CLASSIC 350|METEOR|HNTR|INTERCEPTOR|HIMALAYAN", "Royal Enfield"),
    (r"VESPA|PRIMAVERA|SPRINT ?125|GTS ?(125|300) ?(SUPER|HPE|ABS|3V|IE)|LX ?125", "Vespa"),
    (r"NINJA|^Z\d{3,4}|ZX-|W800|VERSYS|VULCAN", "Kawasaki"), (r"PANIGALE|MONSTER|SCRAMBLER|MULTISTRADA|DIAVEL", "Ducati"),
    (r"GOGORO", "Gogoro"), (r"^NIU|NIU-", "NIU"), (r"SUPER SOCO", "Super Soco"),
    (r"DUKE|^RC ?390|ADVENTURE 390", "KTM"), (r"HUSQVARNA", "Husqvarna"), (r"장고|DJANGO", "Peugeot"),
    (r"TRICITY|NMAX|XMAX|TMAX|MT-0|YZF", "Yamaha"),
    (r"^PCX|CLICK ?125|VARIO|ZOOMER|MSX|ADV ?(125|150|160|350)|FORZA|SUPER ?CUB|NAVI ?110|WW1(25|50)", "Honda"),
]

# 수입·제조사(일부 가림) → 브랜드
MAKER_RULES = [
    (r"혼.코리아", "Honda"), (r"한국모터트레이딩", "Yamaha"), (r"케.알모터스", "KR모터스(효성)"),
    (r"모.스타코리아", "SYM"), (r"디.에이모터스", "DNA모터스(대림)"), (r"스즈키씨엠씨", "Suzuki"),
    (r"비.더블유코리아", "BMW"), (r"다빈월드", "Haojue"), (r"이.로모토", "Vespa"), (r"바이크코리아", "KYMCO"),
    (r"기흥모터스", "Harley-Davidson"), (r"대.기계공업", "Kawasaki"), (r"브.엠케이", "Vespa"),
    (r"바.크뱅크", "바이크뱅크"), (r"에스엘모터스", "SL모터스"), (r"기.인터내셔널", "Royal Enfield"),
    (r"모토로싸", "Ducati"), (r"닷.테이션", "Gogoro"), (r"시엔케이", "CNK(전기)"), (r"인에이블인터내셔널", "NIU"),
    (r"핸디라이프", "Super Soco"), (r"에이비케이", "Aprilia·Moto Guzzi"), (r"트라이엄프|트.이엄프", "Triumph"),
    (r"케이티엠|KTM", "KTM"),
]

# 모델 코드 → 시판명 (확실한 것만)
MODEL_NAMES = [
    (r"^WW125", "Honda PCX 125"), (r"^WW150", "Honda PCX 150"), (r"^NBC110", "Honda Super Cub 110"),
    (r"^NSS350", "Honda Forza 350"), (r"^NSS300", "Honda Forza 300"), (r"^GPD125", "Yamaha NMAX 125"),
    (r"^CZD300", "Yamaha XMAX 300"), (r"^XP5[036]0", "Yamaha TMAX"), (r"^GTS125", "SYM GTS 125"),
    (r"^JOYMAX", "SYM Joymax"), (r"^BEAVER", "KR모터스 Beaver"), (r"^MEGAJET", "KR모터스 Megajet"),
    (r"^GRANTUS", "KR모터스 Grantus"), (r"^UU125", "Suzuki Address 125"),
]


def to_brand(name: str, maker: str) -> str:
    n = str(name).upper().strip()
    for pat, b in NAME_RULES:
        if re.search(pat, n):
            return b
    m = str(maker)
    for pat, b in MAKER_RULES:
        if re.search(pat, m):
            return b
    return "기타"


def to_model(name: str) -> str:
    n = str(name).upper().strip()
    for pat, label in MODEL_NAMES:
        if re.search(pat, n):
            return label
    return str(name).strip()


def main(src: str):
    raw = pd.read_csv(src, low_memory=False)
    out = pd.DataFrame({
        "gu": raw["cmptncLcrtsNm"].astype(str).str.replace("부산광역시", "", regex=False).str.strip(),
        "reg_date": pd.to_datetime(raw["frstRegYmd"], errors="coerce"),
        "fuel": raw["useFuelNm"],
        "size_class": raw["carmdlClsfNm"],
        "vehicle": raw["vhclNm"].astype(str).str.strip(),
        "model_year": pd.to_numeric(raw["mdlYr"], errors="coerce"),
        "use": raw["useSenNm"],
        "dereg_date": pd.to_datetime(raw["ablRegYmd"], errors="coerce"),
        "dereg_reason": raw["ablRegSeNm"],
    })
    out["brand"] = [to_brand(n, m) for n, m in zip(raw["vhclNm"], raw["pdcrNm"])]
    out["model"] = out["vehicle"].map(to_model)
    out.loc[(out["model_year"] < 1990) | (out["model_year"] > 2027), "model_year"] = pd.NA
    out = out.dropna(subset=["reg_date"])
    Path("data").mkdir(exist_ok=True)
    out.to_csv("data/busan_motorcycles.csv.gz", index=False, compression="gzip")
    print(f"{len(out):,}행 저장 · 브랜드 미분류 {(out['brand'] == '기타').mean()*100:.1f}%")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "busan_motorcycles.csv")
