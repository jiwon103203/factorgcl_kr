# FactorGCL — 코스피·코스닥 구현

Duan, Wang & Li, *FactorGCL: A Hypergraph-Based Factor Model with Temporal Residual Contrastive Learning for
Stock Returns Prediction* (AAAI 2025, arXiv:2502.05218)을 한국 주식시장(KOSPI + KOSDAQ)에 맞춰 구현한 코드입니다.
공식 코드와 논문 부록(하이퍼파라미터)이 공개되어 있지 않아, 논문 본문의 수식과 실험 설정을 기준으로 구현했고
본문에 없는 값은 가정값으로 두었습니다(아래 [논문에 없어서 정한 것](#논문에-없어서-정한-것) 참고).

```
x (60일 × 6피처) ─ GRU+BN ─ e_s ─┬─ HyperGCN(업종 0/1 하이퍼엣지 β) ───────────── e_p ─ w_o1 ─┐
                                 └─ e_r = e_s − e_p ─┬─ β_h = σ(e_r·cᵀ), M개 프로토타입        │
                                                     └─ HyperGCN(β_h) ───────────── e_h ─ w_o2 ─┼─ ŷ(Δt=1,5,10,20)
                                                        e_s − e_p − e_h ─ Linear+LReLU ─ e_α ─ w_o3 ─┘
학습 시에만: x′(t+1…t+20) ─ GRU′+BN ─ 같은 β, β_h로 잔차 e′_α ─ InfoNCE(p(e_α), p(e′_α))
손실 = MSE(4개 horizon) + γ·InfoNCE
```

## 구성

```
factorgcl/
  config.py            설정(dataclass ↔ YAML)
  data/prepare.py      사용자 원본 파일 → 날짜×종목 패널(panel.npz)
  data/panel.py        패널 로더, 시가총액 평균·제한 마스크
  data/dataset.py      하루 단면 입력: x, x′, β, 라벨 (미래 정보 차단)
  data/synthetic.py    검증용 합성 데이터 생성기
  model/layers.py      HyperGCN(식 1), GRU 특징추출기
  model/factorgcl.py   FactorGCL(식 5–11), GRU 베이스라인
  rolling.py           롤링 학습/검증/테스트 구간 + 누수 방지 gap
  train.py             학습(조기종료) / 예측
  evaluate.py          IC, ICIR, RankIC
  backtest.py          TopK 분할보유 백테스트(한국 거래 제약 반영), 성과지표
scripts/
  prepare_data.py      원본 → 패널
  dataguide_to_long.py DataGuide 시계열(Time Series, Company) 엑셀 추출본 → 긴 형식 (+ 업종 파일)
  wide_to_long.py      항목별 와이드(날짜×종목) CSV → 긴 형식
  run_rolling.py       롤링 학습 + 표본외 예측
  run_backtest.py      백테스트 + 리포트(csv, 차트)
  run_paper.sh         실데이터 전체 실험(본 모델·베이스라인·ablation·M 민감도·백테스트)
  run_smoke.sh         합성 데이터 end-to-end 검증
configs/default.yaml   실데이터 설정(논문 값 + 가정값 표시)
configs/smoke.yaml     합성 데이터 검증용 축소 설정
tests/                 pytest: HyperGCN 수식, 누수, 데이터 규칙, 백테스트 체결·비용
```

## 데이터 형식

`scripts/prepare_data.py`가 읽는 파일은 3개입니다. CSV(UTF-8 또는 CP949)나 parquet을 쓸 수 있고,
컬럼 이름은 영문·한글 모두 인식합니다(`factorgcl/data/prepare.py`의 `COLUMN_ALIASES` 참고).

**기간**: 2013-01-01부터 최신일까지 필요합니다. 첫 테스트 연도(2020)의 학습 구간이 2014-01에 시작하고,
여기에 60거래일 lookback이 더해지기 때문입니다.
**범위**: 코스피·코스닥 **보통주 전체이며, 상장폐지 종목을 반드시 포함**해야 합니다. 빠지면 생존편향이 생깁니다.

### 1) 가격 파일 `prices` — 한 행 = (일자, 종목), 필수

| 컬럼 | 필수 | 내용 | 인식하는 한글명 |
|---|---|---|---|
| `date` | 필수 | 거래일 | 일자, 날짜, 거래일 |
| `code` | 필수 | 종목코드(`A005930`, `5930`도 정규화됨) | 종목코드, 단축코드 |
| `open` `high` `low` `close` | 필수 | **수정주가** | 수정시가, 수정고가, 수정저가, 수정주가(수정종가) |
| `volume` | 필수 | **수정거래량**. 거래정지일은 0이거나 행이 없어도 됨 | 수정거래량, 거래량 |
| `market` | 필수* | `KOSPI`/`KOSDAQ`(유가증권시장·코스닥, DataGuide의 `KS`/`KQ`도 인식. 코넥스·K-OTC·`EX`는 학습 제외). **일자별 값**이라 이전상장이 반영됨 | 시장구분, 시장 |
| `value` | 강력 권장 | 거래대금(원). VWAP = 거래대금 / 수정거래량 | 거래대금 |
| `mktcap` | 권장 | 시가총액(**원 단위**). 대형주 유니버스와 [시가총액 제한](#시가총액-제한)에 씀(없으면 대형주 유니버스는 거래대금으로 정함) | 시가총액 |
| `name` | 권장 | 종목명. 우선주·스팩·리츠·ETF 제외에 씀 | 종목명 |
| `vwap` | 선택 | VWAP를 직접 줄 때 | |
| `exclude` | 선택 | 1/True인 행은 제외(관리종목 등을 빼고 싶을 때) | 제외 |

\* `market`이 없으면 `--meta` 파일(`code, market[, name]`)로 줄 수 있지만, 그러면 시장구분이 고정값이 됩니다.

- 우선주는 코드 끝자리가 0이 아니거나 이름이 `…우`, `…우B` 형태이면 제외합니다.
  스팩·리츠·인프라펀드·ETF/ETN은 이름으로 제외합니다.
- VWAP가 당일 [저가, 고가] 밖으로 나가면 자동으로 (H+L+C)/3으로 대체하고, 그 비율을 `meta.json`의
  `vwap_fallback_share`에 기록합니다. 유상증자 같은 수정 사유에서 거래량 수정 방식이 다르면 이런 경우가 생깁니다.
  `value`가 없으면 전부 (H+L+C)/3이 됩니다.

### 2) 업종 파일 `industry` — prior factor(사전 하이퍼엣지), 본 모델에 필수

`code, industry[, date]` 형식입니다.
- **`date`가 있으면 시점별(point-in-time) 스냅샷**으로 처리합니다. 각 스냅샷은 다음 스냅샷 전까지 유지됩니다.
  권장 방식입니다.
- `date`가 없으면 현재 분류를 과거 전체에 적용합니다. 이 경우 **미래 정보가 섞이므로** 리포트에 경고가 남습니다.
- 논문은 중국 2차 산업분류 83개를 썼습니다. 세분화 수준이 비슷한 분류(예: WICS 소분류)를 권장합니다.
- `--industry` 없이도 준비 단계는 돌아가지만(가격 데이터 점검, GRU 베이스라인용), 이때 FactorGCL의 사전 팩터 모듈은
  하이퍼엣지가 없어 "-wo Prior"와 같아집니다. 실행 로그에 경고가 남습니다.

### 3) 유니버스 파일 `universe` — 선택

`date, code, universe`(예: `KOSPI200`, `KOSDAQ150` 구성종목 스냅샷) 형식입니다. 이 파일이 없으면 백테스트
유니버스를 **매일 시가총액(없으면 거래대금) 20일 평균 상위 N개**로 근사합니다.
있으면 `configs/default.yaml`의 `backtest.universes`에 `membership: KOSPI200`처럼 지정합니다.

### DataGuide 시계열 추출본

DataGuide의 *Time Series (Company)* 엑셀 파일(행 = 종목×항목, 열 = 날짜)은 그대로 변환할 수 있습니다.
항목 이름(수정주가·수정시가·수정고가·수정저가·수정거래량·거래대금·시가총액·시장구분)을 자동으로 인식하고,
가격이 비어 있는 날(상장 전·상장폐지 후)은 버립니다. 시트를 스트리밍으로 읽으므로 수백 MB 파일도 메모리를 적게 씁니다
(385MB 파일 기준 약 5분 30초).
```bash
python scripts/dataguide_to_long.py --src kse_kdx_raw.xlsx --out data/raw/prices.parquet
```
업종은 같은 방식의 시계열 추출에서 `WICS업종명(소)`·`(중)`·`(대)` 같은 텍스트 항목을 일별로 받으면 됩니다.
다른 시트에 있어도 되며(`--sheet`), 항목마다 시점별 업종 파일이 만들어집니다. 파일에는 분류가 바뀐 날만 남고,
상장폐지 등으로 값이 비는 구간은 "미분류"로 처리됩니다.
```bash
python scripts/dataguide_to_long.py --src kse_kdx_raw.xlsx --sheet Sheet2 --no-prices \
  --industry-item "WICS업종명(소)=data/raw/industry.csv" "WICS업종명(중)=data/raw/industry_wics_m.csv"
```
WICS 소분류는 83개로, 논문이 쓴 중국 2차 산업분류 수(83개)와 같습니다. 그래서 기본 사전 팩터로 씁니다.
중분류(30개)는 비교 실험(`run_paper.sh`의 `variants` 단계)에 씁니다.

### 항목별 와이드 CSV

항목별로 날짜×종목 시트를 CSV로 저장했다면, 헤더는 종목코드 한 줄만 남기고 첫 열은 날짜로 둔 뒤 아래처럼 합칩니다.
```bash
python scripts/wide_to_long.py --out data/raw/prices.parquet \
  --field open=open.csv high=high.csv low=low.csv close=close.csv volume=volume.csv value=value.csv mktcap=mktcap.csv market=market.csv
```

## 실행

```bash
pip install -r requirements.txt        # GPU면 CUDA 빌드 torch를 먼저 설치
```
```bash
python -m pytest -q tests              # 수식·누수·백테스트 테스트
```
```bash
./scripts/run_smoke.sh                 # 합성 데이터로 전체 파이프라인 확인 (CPU 4코어 약 40분)
```

실데이터(`data/raw/prices.parquet`, `data/raw/industry.csv`)를 준비한 뒤 아래를 실행합니다.
DataGuide 추출본(`kse_kdx_raw.xlsx`: Sheet1 가격, Sheet2 WICS)이라면 위의 변환 명령 두 개를 먼저 실행합니다.
```bash
RAW=data/raw ./scripts/run_paper.sh
```
순위 라벨 버전과 WICS 중분류 버전까지 비교하려면 `variants` 단계를 넣습니다.
```bash
RAW=data/raw STAGES="prepare main baseline ablation variants backtest" ./scripts/run_paper.sh
```
단계를 나눠 실행하려면 다음과 같이 합니다.
```bash
python scripts/prepare_data.py --prices data/raw/prices.parquet --industry data/raw/industry.csv --out data/processed --start 2013-01-01
```
```bash
python scripts/run_rolling.py --config configs/default.yaml --out runs/factorgcl --resume
```
```bash
python scripts/run_rolling.py --config configs/default.yaml --out runs/gru --resume --set model.model_type=gru
```
```bash
python scripts/run_backtest.py --config configs/default.yaml --out reports/main --runs runs/factorgcl runs/gru
```
- `prepare_data.py`는 결과 리포트(종목 수, VWAP 대체 비율, 업종 커버리지 등)를 출력합니다. 먼저 이 리포트부터 확인하세요.
- `--set section.key=value`로 설정을 덮어씁니다. 예: `model.n_hidden_factors=64`, `train.device=cuda:1`,
  `train.max_train_days=600`(에폭당 표본 일수 제한, 속도 조절용).
- `--resume`을 주면 연도별 구간 중 이미 끝난 것은 건너뜁니다.
- 시가총액으로 종목을 거르려면 `data.min_mktcap`, `data.max_mktcap`(금액), `data.top_n_mktcap`(순위)을 씁니다
  (아래 [시가총액 제한](#시가총액-제한)).
- 산출물:
  - `runs/<이름>/`: 구간별 `model.pt`, `preds.parquet`(종목·일자별 예측, 표준화 라벨, 원수익률), `train_info.json`과
    전체 `preds_all.parquet`, `ic_summary.csv`, `log.txt`
  - `reports/<이름>/`: `summary.csv`(유니버스별 IC·AR·IR·RoMaD·CAGR·MDD·회전율), `ic_by_universe.csv`,
    `daily_*.csv`, `yearly_*.csv`, `cum_excess.png`

**소요 시간(측정치)**: 이 저장소를 만든 CPU 4코어 환경에서, 종목 약 380개 단면 기준 FactorGCL은 에폭당 약 35초
(학습일 500일)였습니다. 실데이터 규모(종목 약 2,500개, 학습일 약 1,200일)에서 CPU로 돌리면 아래와 같습니다.
- FactorGCL: 학습일 하루당 약 0.44초로 에폭당 약 9분입니다. 조기종료까지 20~30 에폭이 걸리면 연도별 구간 하나에
  3~4.5시간, 7개 구간 전체에 하루 정도 걸립니다.
- GRU 베이스라인: 에폭당 약 6분입니다.
- GPU에서는 훨씬 빠를 것으로 예상하지만 측정하지는 않았습니다.
따라서 본 실험은 GPU에서 돌리는 것을 전제로 합니다.

### 시가총액 제한

유니버스에 시가총액 하한·상한(금액)이나 순위 제한을 둘 수 있습니다. 금액 단위는 **억원**이고 0이면 제한이
없습니다(기본값). 판단 기준은 t일까지의 시가총액 평균이라 t일 종가 이후의 정보는 쓰지 않습니다.

| 설정 | 적용 대상 | 평균 기간 |
|---|---|---|
| `data.min_mktcap`, `data.max_mktcap` | 학습·검증·예측 단면 전체. IC도 이 종목들로 계산 | `data.mktcap_window`(기본 20일) |
| `data.top_n_mktcap` | 위와 같음. 매일 시가총액 상위 N개만 남김 | `data.mktcap_window`(기본 20일) |
| `backtest.universes.<이름>.min_mktcap`, `.max_mktcap` | 해당 백테스트 유니버스(벤치마크 포함) | `backtest.size_window`(기본 20일) |
| `backtest.universes.<이름>.size` | 위와 같음. 매일 상위 N개만 남김 | `backtest.size_window`(기본 20일) |

```bash
python scripts/run_rolling.py --config configs/default.yaml --out runs/factorgcl_500eok --resume --set data.min_mktcap=500
```
- `data.min_mktcap=500`이면 시가총액 500억원 미만 종목을 학습에서도, 예측에서도 뺍니다. 그 결과 횡단면 라벨
  표준화도 남은 종목끼리 합니다. 학습 로그 첫머리에 하루 평균 종목 수가 몇 개에서 몇 개로 줄었는지 찍힙니다.
- 백테스트 유니버스에서는 시가총액 제한을 먼저 적용하고 그 안에서 `size` 상위 N개를 고릅니다. 예를 들어
  `{market: KOSDAQ, size: 150, max_mktcap: 10000}`은 "시가총액 1조원 이하 코스닥 종목 중 상위 150개"입니다.
  구성종목 파일(`membership`)과 함께 쓰면 두 조건을 모두 만족하는 종목만 남습니다.
- 학습 쪽에만 제한을 걸면 예측은 제한을 통과한 종목에만 있지만, `size: 0`인 백테스트 유니버스의 벤치마크에는
  작은 종목이 그대로 들어갑니다. 비교를 맞추려면 백테스트 유니버스에도 같은 제한을 겁니다.
- `mktcap` 컬럼이 없거나 원 단위가 아니면(중앙값이 10억원 미만이면 백만원·천원 단위로 보고) 오류를 냅니다.
  시가총액 값이 없는 종목은 제한을 통과하지 못합니다.
- 금액 기준이라 같은 500억원이라도 2014년과 2025년의 시장 내 위치가 다릅니다. 시기와 상관없이 시장 내 위치를
  맞추려면 아래 순위 기준을 씁니다.

**순위 기준** (`data.top_n_mktcap`)
```bash
python scripts/run_rolling.py --config configs/default.yaml --out runs/factorgcl_top300 --resume --set data.top_n_mktcap=300
```
```bash
python scripts/run_backtest.py --config configs/default.yaml --runs runs/factorgcl_top300 --out reports/top300 --set 'backtest.universes.all_top300={market: ALL, size: 300}'
```
- 매일 코스피·코스닥을 **합쳐서** 시가총액(20일 평균) 상위 N개만 학습·검증·예측에 씁니다. 순위는 그날 상장된
  코스피·코스닥 종목 사이에서 매기므로, 백테스트 유니버스 `{market: ALL, size: N}`과 같은 종목 집합입니다.
  거래정지일에도 순위는 유지됩니다.
- 금액 제한과 함께 주면 금액 제한을 먼저 적용하고 그 안에서 상위 N개를 고릅니다.
- 상위 N개 가운데 상장 60거래일 미만이거나 거래일 비율이 모자란 종목은 원래 규칙대로 빠지므로, 하루 종목 수는
  N보다 조금 적습니다. 실제 수는 학습 로그 첫머리에 찍힙니다.
- `N`이 `data.min_stocks`(기본 50)보다 작으면 모든 날이 건너뛰어지므로 오류를 냅니다. 원 단위 점검은 하지
  않지만(순위는 단위와 무관) `mktcap` 컬럼은 있어야 합니다.
- `run_backtest.py`의 `--set`은 한 번만 쓰고 그 뒤에 항목을 모두 나열합니다. `--set`을 여러 번 쓰면 마지막 것만
  적용됩니다. 중괄호와 공백이 있으므로 항목마다 작은따옴표로 감쌉니다.

## 논문 설정과의 대응

| 항목 | 논문 (중국 A주) | 이 구현 (코스피·코스닥) |
|---|---|---|
| 종목 | 5,028개(거래정지·이상 종목 제외) | 코스피+코스닥 보통주, 상장폐지 포함. 매일 60일 중 90% 이상 거래된 종목(선택: 시가총액 제한) |
| 기간 | 2014-01 ~ 2023-06, 테스트 2020-01 ~ 2023-06 | 2013-01 ~ 최신, 테스트 2020-01 ~ 2026 |
| 분할 | 학습 5년 : 검증 1년 : 테스트 2년, 롤링 | 학습 5년 : 검증 1년, 테스트 1년씩 매년 재학습(논문의 재학습 주기는 미공개) |
| 입력 x | 60일 × (시·고·저·종·VWAP·거래량) | 동일 |
| 라벨 | VWAP 기준 t+1 → t+1+Δt, 횡단면 표준화, Δt=1,5,10,20 | 동일(표준화 전 1%/99% 윈저라이즈) |
| prior factor | 2차 산업 83개(0/1) | 사용자 제공 업종 분류(0/1), 시점별 |
| 미래 데이터 x′ | T′ = 20 | 동일(t+1 … t+20) |
| 은닉 팩터 수 M | 4 ~ 128 실험, 32 부근 최적(Fig. 6) | 32(`run_paper.sh`의 `msens` 단계로 4~128 재현) |
| 백테스트 유니버스 | CSI300 / CSI500 | 코스피 대형 200 / 코스닥 상위 150(또는 구성종목 파일) |
| 전략 | TopK=30, Δt=10, 매일 매수 후 Δt일 보유 | 동일(자금 10분할, 매일 1/10 교체, VWAP 체결) |
| 비용 | 0.3% | 매수 0.1% + 매도 0.2% = 왕복 0.3%(매도에 거래세 반영, 설정 변경 가능) |
| 벤치마크 | 동일가중 CSI300 / CSI500 | 동일가중 유니버스 |
| 지표 | IC, ICIR / AR, IR, RoMaD(초과수익) | 동일 + RankIC, CAGR, MDD, 회전율, 연도별 수익 |

## 논문에 없어서 정한 것

1. **하이퍼파라미터**: H=64, GRU 2층, lr=2e-4, epoch 50 / 조기종료 10, τ=0.1, γ=0.1, 투영 차원 64를 가정했습니다.
   `configs/default.yaml`에 `(assumed)`로 표시했습니다. 실데이터에서는 검증셋으로 τ, γ, H, lr을 조정해 보길 권합니다.
2. **BatchNorm 위치**: 논문은 "GRU with a batch normalization"이라고만 씁니다. 여기서는 GRU 마지막 은닉상태에
   BN을 적용했습니다. 하루 단면이 하나의 배치이므로 종목 간 정규화가 됩니다.
3. **피처 정규화**: Qlib Alpha360 방식을 따랐습니다(비교 베이스라인이 Qlib 계열이라 이렇게 추정).
   - 가격: 로그(각 날의 가격 / 창 마지막 날 종가)
   - 거래량: 로그(1+거래량) − 창 평균
   - 이어서 robust z-score(중앙값·MAD)로 정규화하고 ±3에서 자릅니다. 이 통계는 **각 구간의 학습 기간에서만** 추정합니다.
4. **미래 창 x′**:
   - t+1 … t+20을 과거 창과 같은 방식으로 정규화합니다.
   - 인코딩은 별도 GRU(φ′_feat)가 맡고, prior·hidden HyperGCN은 공유합니다.
   - β와 β_h는 과거 창에서 구한 값을 씁니다(식 10).
   - 학습할 때만 쓰고, 예측할 때는 쓰지 않습니다.
5. **대조학습의 두 알파**:
   - 과거 쪽: 식 (7)의 출력 e_α
   - 미래 쪽: 식 (10)의 잔차 e′_α
   - 식대로 비대칭입니다. `model.cl_future_alpha_module=true`로 두면 미래 쪽에도 알파 층을 적용해 대칭으로 만듭니다.
6. **InfoNCE**: 식 (11)대로 단방향(과거 → 미래)이고, 미래 창이 온전한 종목만 씁니다.
7. **결측 라벨**: 거래정지나 상장폐지로 라벨이 없는 (종목, horizon) 쌍은 MSE에서 뺍니다.
8. **조기종료 기준**: 검증 기간의 일별 IC를 4개 horizon에 걸쳐 평균한 값입니다.
9. **누수 방지 gap**: 각 학습·검증 구간의 마지막 21거래일을 버립니다. 이 날들은 라벨이나 미래 창이 다음 구간에 걸치기 때문입니다.
10. **업종이 없는 종목**: prior 하이퍼엣지에 속하지 않으므로 사전 팩터 메시지가 0입니다(HyperGCN의 차수 0 처리).
11. **백테스트 체결 규칙**:
    - 체결가는 VWAP입니다.
    - 상한가에 잠긴 날(고가=저가, +29.5% 이상)에는 매수하지 않습니다.
    - 하한가에 잠겼거나 거래정지된 날에는 매도하지 못해 다음 교체일까지 보유합니다.
    - 상장폐지된 종목은 마지막 가격으로 현금화합니다. 정리매매 가격이 데이터에 있으면 그대로 반영됩니다.
12. **지표 정의**:
    - ICIR = 일별 IC의 평균 / 표준편차(연율화하지 않음, 논문 수치와 같은 규모)
    - AR·IR·RoMaD = 일별 초과수익의 산술합 기준(Qlib `risk_analysis` 방식)
13. **학습 라벨 선택지**: 기본은 논문대로 횡단면 z-score입니다. 국내 데이터의 짧은 동작 확인에서 Pearson IC가
    RankIC보다 크게 낮게 나와, 극단 수익률에 덜 민감한 순위 라벨(`data.label_norm=rank`)도 고를 수 있게 했습니다.
    어느 쪽으로 학습하든 IC 평가와 조기종료는 같은 z-score 라벨로 하므로 결과를 바로 비교할 수 있습니다.

## 검증 결과 (합성 데이터)

`./scripts/run_smoke.sh`로 생성한 합성 데이터(400종목, 2016~2019, 업종 12개)에서 실행한 결과입니다.
은닉 팩터 4개를 심어 두었습니다. 설정은 `configs/smoke.yaml`(H=32, M=8, 6개월 단위 롤링 3회, CPU)입니다.

**테스트 구간(2018-07 ~ 2019-12) IC / ICIR**

| 모델 | Δt=1 | Δt=5 | Δt=10 | Δt=20 |
|---|---|---|---|---|
| FactorGCL | 0.066 / 0.53 | 0.079 / 0.56 | 0.040 / 0.29 | 0.021 / 0.14 |
| GRU 베이스라인 | 0.057 / 0.50 | 0.035 / 0.24 | 0.008 / 0.05 | 0.003 / 0.02 |
| 은닉 팩터 제거(-wo Hidden) | 0.061 / 0.52 | 0.078 / 0.58 | 0.030 / 0.22 | 0.025 / 0.16 |
| 대조학습 제거(-wo CL) | 0.066 / 0.56 | 0.079 / 0.61 | 0.032 / 0.26 | 0.021 / 0.14 |

**TopK 백테스트**(TopK=10, Δt=10, 비용 반영). 동일가중 유니버스 대비 초과수익의 연율 AR / IR입니다.

| 모델 | 코스피 대형 60 | 코스닥 상위 90 |
|---|---|---|
| FactorGCL | 10.6% / 1.82 | 3.8% / 0.63 |
| GRU 베이스라인 | 0.2% / 0.03 | −1.3% / −0.24 |
| 은닉 팩터 제거 | 4.2% / 0.66 | −2.4% / −0.34 |
| 대조학습 제거 | 10.4% / 1.97 | 1.1% / 0.19 |

해석:
- **파이프라인 전체가 동작합니다.** 준비 → 롤링 학습 → 예측 → 백테스트가 상장·상장폐지·거래정지·상한가·
  이전상장·업종 재분류·우선주/스팩이 섞인 데이터에서 끝까지 돌아갑니다.
- **미래 정보 누수 테스트를 통과합니다.** 특징·적격성은 t 이후 데이터를 바꿔도 같고, 라벨은 t+1 … t+1+Δt만
  씁니다. 롤링 구간 사이 gap도 확인합니다. 이 테스트들은 일부러 하루 앞을 보게 만든 코드에서는 실패하는 것도 확인했습니다.
- **FactorGCL이 GRU 베이스라인보다 긴 horizon에서 뚜렷하게 낫습니다.** 업종·은닉 팩터의 모멘텀을 심어 둔
  데이터라 하이퍼그래프 구조가 이를 잡아냈다는 뜻입니다.
- **ablation끼리의 차이는 작고, 시드 1개 결과라 의미 있는 차이로 볼 수 없습니다.** 은닉 팩터 제거가 Δt=10과
  코스닥 백테스트에서 낮게 나온 정도입니다.
- 합성 데이터 수치는 실제 시장 성과와 무관합니다.

## 주의사항

- 합성 데이터 결과는 **파이프라인이 동작하는지와 정보 누수가 없는지를 확인한 것**입니다. 실제 시장 성과를 뜻하지 않습니다.
- 공식 코드가 없어서 논문 수치를 그대로 재현한다는 보장은 없습니다. 위의 가정이 결과에 영향을 줄 수 있습니다.
- VWAP 체결과 고정 비용 가정은 소형주에서 낙관적일 수 있습니다. 시장충격과 슬리피지는 반영하지 않습니다.
- 시가총액 상위 N개는 실제 KOSPI200·KOSDAQ150과 다릅니다(지수는 섹터 대표성·유동성 요건을 따름).
  구성종목 이력 파일이 있으면 그것을 쓰세요.
- 거래세율은 연도별로 바뀌었습니다. 필요하면 `backtest.sell_cost`를 연구 목적에 맞게 바꾸세요.
