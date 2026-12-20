# BikeFit 1.0 · AI 중고 오토바이 시세·추천 코치

중고 오토바이 거래 데이터로 학습한 AI가 매물의 적정가를 판별하고, 라이더 성향 진단으로 나에게 맞는 바이크를 추천하는 Streamlit 웹앱입니다.

- 비밀번호: `kmis`
- 데이터
  - 국내 이륜차 등록: 공공데이터포털 [국토교통부_이륜자동차정보 서울경기 외](https://www.data.go.kr/data/15152251/fileData.do) (약 131만 건, 2013년~)
  - 국내 기준가격·잔가율: 서울 열린데이터광장 [서울특별시 시가표준액(차량) 2026](https://data.seoul.go.kr/dataList/OA-22864/S/1/datasetView.do) (이륜자동차 4,808건)
  - 중고 매물(AI 학습): Kaggle [Used Bikes Prices in India](https://www.kaggle.com/datasets/saisaathvik/used-bikes-prices-in-india) (droom.in, 중복 제거 후 7,290건)
  - 신차 스펙(성향 추천): Kaggle [MotorBikes in Indian Market 2022](https://www.kaggle.com/datasets/rajeshrampure/motorbikes-in-indian-market-2022)

## 폴더 구조

```
bikefit/
├── app.py                 # 진입점: 비밀번호, 페이지 메뉴
├── core.py                # 데이터 정제, 모델 학습, 공통 스타일·위젯
├── views/
│   ├── home.py            # 서비스 소개, 비즈니스 모델, 수익 시뮬레이터
│   ├── explore.py         # 데이터 탐색 (요약, 변수 정보, 시각화, 상관관계, 감가 인사이트)
│   ├── model_lab.py       # 모델 3종 비교, 하이퍼파라미터, 변수 중요도
│   ├── kr_price.py        # 국내 적정가 판별: 시가표준액 기준가격 × AI 시장 잔존율
│   ├── korea_market.py    # 국내 등록 데이터: 인기 브랜드·모델, 연도별 추이, 지역별 현황, 생존 분석
│   ├── price_check.py     # 해외 매물 시세 판별: 감가 요인, 감가 곡선, 도시별 시세, 협상 코치, 리포트
│   ├── rider_test.py      # 라이더 성향 진단 (16유형) + 바이크 추천
│   └── deals.py           # 저평가 매물 레이더
├── data/
│   ├── used_bikes.csv            # 중고 매물 데이터 (Kaggle 원본)
│   ├── bike_specs.csv            # 신차 스펙 데이터 (Kaggle 원본)
│   ├── kr_registrations.parquet  # 국내 이륜차 등록 (prep_korea.py로 가공, 등록번호 제외)
│   └── kr_models.csv             # 국내 모델 카탈로그 (시가표준액 기준가격 연결)
├── prep_korea.py          # 공공데이터 원본(등록 정보·시가표준액) → 앱용 데이터 가공 스크립트
├── .streamlit/config.toml # 테마
└── requirements.txt
```

## 내 컴퓨터에서 실행

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Community Cloud 배포 (제출용 링크 만들기)

1. GitHub에 새 저장소(Public)를 만들고 이 폴더 안의 파일을 그대로 올립니다. `app.py`가 저장소 맨 위에 있어야 합니다.
   `.streamlit` 폴더는 이름이 점으로 시작해 웹 업로드에서 빠질 수 있으니, 올라갔는지 확인하세요.
2. https://share.streamlit.io 에 GitHub 계정으로 로그인합니다.
3. **Create app → Deploy a public app from GitHub**를 누르고 저장소, 브랜치(main), Main file path(`app.py`)를 고릅니다.
4. App URL을 원하는 이름(예: `bikefit-학번`)으로 정하고 **Deploy**를 누릅니다. 몇 분 뒤 `https://이름.streamlit.app` 링크가 생깁니다.
5. 무료 앱은 한동안 접속이 없으면 잠듭니다. 제출 직전과 채점 기간에 한 번씩 접속해 깨워 두세요.

## 주요 기술

- 모델: Ridge 선형회귀, Random Forest, HistGradientBoosting (scikit-learn). 목표값은 log(거래가).
- 최적 모델은 테스트셋 평균 오차율(MAPE)로 선택하고, 가격 범위는 분위수(10%/90%) 부스팅으로 추정합니다.
- 국내 적정가 = 시가표준액 기준가격 × 시장 잔존율. 시장 잔존율은 해외 매물로 학습한 헤도닉 가격 모형(모델 계열 고정효과 + 경과 연수·주행거리·소유주 수)으로 계산합니다.
- 등록 데이터와 시가표준액은 원동기형식 코드로 연결(95%)하고, 가려진 제작자명은 시가표준액의 제작사로 복원했습니다.
- 카플란-마이어 방법으로 차급·브랜드별 등록 유지 기간을 분석합니다.
- 성향 진단 추천에는 국내 운행 점유율을 국내 인기도(10%)로 반영합니다.
- 저평가 매물 레이더는 5겹 교차검증 예측값을 사용해 자기 자신을 학습한 모델로 판정하지 않습니다.
- 생성형 AI 협상 메시지는 사용자가 입력한 OpenAI API 키로만 동작하며 키는 저장하지 않습니다.
