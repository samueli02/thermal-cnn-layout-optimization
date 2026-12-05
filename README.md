# CNN과 수치 미적분을 활용한 가상 기판 열원 배치 최적화

김사무엘 / 2023110299 / 소프트웨어랩 Term Project

GitHub 저장소: https://github.com/samueli02/thermal-cnn-layout-optimization

부품 4개의 위치와 발열량을 입력하면 CNN이 온도 지도를 예측하고, 좌표 미분으로 배치를 조정한 뒤 열전도 방정식을 다시 풀어 온도 감소를 확인하는 Python 프로그램입니다.

## 이번에 완료한 범위

- Python GUI, 실제 CNN 학습, 배치 최적화, 수치 검증, 결과 그래프와 원자료, 제공 양식의 Word/PDF 계획서, 발표자료 PPTX/PDF 12장과 Word 발표 대본.
- 시험 배치 200개의 온도장 R² **0.997678**, RMSE **0.6596 K**.
- 기준 배치의 96×96 검증 최고 온도 **83.7526 → 51.6024°C**.
- 25°C 주변온도 대비 최대 온도 상승량 **54.72% 감소**. 섭씨 온도 자체의 감소율과 다릅니다.
- 추가 초기 배치 5개 모두 정밀 계산에서 개선됐습니다. 이 중 1개는 최적화기의 수렴 성공 상태가 아니므로 전역 최적이나 완전 수렴으로 표현하지 않습니다.

**데이터는 직접 생성한 가상 기판의 시뮬레이션 데이터입니다. HSLD 원본이나 실제 PCB 측정 데이터로 학습한 결과가 아닙니다.** HSLD와 관련 논문은 문제 구성과 방법의 참고자료입니다.

## 실행 방법

### Python 설치 없이 확인

[Windows 실행본 다운로드](https://github.com/samueli02/thermal-cnn-layout-optimization/releases/latest/download/Thermal_CNN_Windows.zip)에서 받은 `Thermal_CNN_Windows.zip`을 전부 압축 해제한 뒤 `Thermal_CNN_Lab.exe`를 실행합니다. `_internal`, `models`, `results` 폴더를 함께 유지해야 합니다. 학습 모델이 들어 있어 첫 실행 시 재학습이나 인터넷이 필요 없습니다. Windows 64비트용이며 다른 운영체제에서는 아래 소스 실행 방법을 사용합니다.

### 소스코드 실행

Python 3.12가 필요합니다. 이 README가 있는 폴더에서 터미널을 열고 실행합니다.

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe src\thermal_app.py
```

`실행.cmd`도 같은 과정을 수행합니다. 최초 의존성 설치에는 인터넷이 필요합니다. 프로그램은 데이터와 학습 모델을 동봉했으므로 설치 후 오프라인 실행 가능합니다. 다른 프로젝트의 Anaconda 환경에 덧씌우지 말고 위의 별도 환경을 사용하세요.

저장한 학습 모델로 시험 평가와 최적화를 재실행:

```bat
.venv\Scripts\python.exe src\run_experiment.py --cases 5
```

CNN을 처음부터 다시 학습하고 모든 검증을 실행:

```bat
.venv\Scripts\python.exe src\run_experiment.py --train --epochs 100 --cases 5
```

동봉된 `data/thermal_dataset.npz`가 없으면 동일 seed로 생성합니다. 데이터와 학습 모델을 바꾸는 재학습은 기존 결과를 덮어쓰므로 필요하면 폴더를 복사한 뒤 실행하세요.

## 프로그램 사용 순서

1. 기본 입력으로 ‘현재 배치 예측·계산’을 누릅니다. CNN과 같은 격자의 열해석을 비교하고 96×96 계산값을 확인합니다.
2. x/y 좌표를 12~88 mm 범위로 변경합니다. 부품 중심 간 거리는 20 mm 이상이어야 합니다.
3. ‘CNN으로 배치 최적화·검증’을 누릅니다. 후보는 CNN 예측값으로 선택하고, 선택이 끝난 후 실제 열방정식으로 재계산합니다.
4. 온도 감소와 추천 좌표를 확인합니다. 재계산에서 개선되지 않으면 프로그램이 이를 알려줍니다.
5. ‘결과 저장’으로 PNG 그래프, CSV 온도 지도, JSON 좌표·조건을 저장합니다.

기본 부품별 발열량은 2, 1.5, 1, 0.8 W입니다. CNN 최적화 허용 범위는 각각 1.5~2.5, 1.125~1.875, 0.75~1.25, 0.6~1.0 W입니다. 이 범위 밖에서는 열해석은 가능하지만 CNN 최적화를 제한합니다.

## 연계 강의와 실제 적용 위치

| 강의 | 실제 적용 |
|---|---|
| 8강 CNN | `thermal_cnn.py`의 작은 U-Net. 2차원 합성곱, 평균 풀링, 업샘플링과 연결로 열원 지도에서 온도 지도를 회귀 |
| 3강 미분·적분 | `thermal_physics.py`의 열전도 공간 차분, 셀 면적을 이용한 발열량·방열량 적분. `thermal_cnn.py`의 좌표 자동미분과 중앙차분 교차 확인 |

## 코드 구성

| 파일 | 설명할 핵심 |
|---|---|
| `src/thermal_physics.py` | 열원 분포, 열방정식, 행렬 구성, 에너지 보존, 독립 CG 계산 |
| `src/thermal_cnn.py` | 데이터 생성, CNN 구조, 학습, 예측, 좌표 미분, 제약 최적화 |
| `src/run_experiment.py` | 전체 실험 순서, 시험셋 평가, 추가 배치 시험, 그래프와 결과 저장 |
| `src/thermal_app.py` | 사용자 입력, 버튼, 그래프, 작업 중 상태, 결과 저장 |

`models/thermal_cnn.pt`는 학습 가중치이며 소스코드가 아닙니다. GUI 실행에는 이 파일이 필요합니다. 시험 성능 보기에는 `results/summary.json`도 필요합니다.

## 물리 모델과 미적분

평판의 정상상태 온도 상승량 θ=T−25에 대해 다음 방정식을 풉니다.

`−k·t·(∂²θ/∂x² + ∂²θ/∂y²) + h·θ = q(x,y)`

- 기판 크기 0.1×0.1 m, 열전도율 k=15 W/(m·K), 두께 t=0.002 m, 면 대류계수 h=8 W/(m²·K).
- 왼쪽 가장자리의 y=0.025~0.075 m 구간은 25°C, 나머지 가장자리는 단열입니다. 면 대류는 기판 전체에서 적용됩니다.
- 이 값은 실제 재질을 측정한 값이 아니라 실험을 위한 고정 가정입니다.
- 열원은 표준편차 4.5 mm의 가우스 분포입니다. 실제 직사각형 칩의 정밀 형상을 표현하지 않습니다. 간격 제약은 열원 중심 간 거리에 대한 조건입니다.
- `sum(q)·Δx·Δy = sum(부품 발열량)`이 되도록 열원을 정규화합니다.
- 온도 지도 평균제곱오차는 `∫∫(예측−정답)² dA / A`의 동일 격자 근사입니다. 학습 손실에는 공간 차분 오차와 최고 온도 오차도 추가했습니다.
- 최적화는 `logsumexp`로 최고 온도를 매끄럽게 근사하고, 자동미분으로 좌표별 기울기를 구해 SLSQP에 전달합니다. 열원 분포를 연속 함수로 만들어 픽셀 반올림에서 미분이 끊기는 문제를 피했습니다.

## 데이터와 학습

- 데이터 2,000개를 서로 다른 배치 단위로 생성: 학습 1,600 / 검증 200 / 시험 200.
- seed=42. 모든 샘플은 같은 물리 모델을 사용하며 위치와 발열량을 변경합니다.
- 검증 RMSE로 100 epoch 중 최선 모델을 선택했습니다(선택 epoch=99). 시험셋은 학습과 모델 선택에 사용하지 않았습니다.
- 3채널 입력: 발열량 분포, x 좌표, y 좌표. 출력: 1채널 온도 상승량.
- 학습 시간은 이 PC에서 약 171.5초였으며 장비에 따라 달라집니다.
- 데이터 파일은 약 15 MB이므로 안내서의 50 MB 기준보다 작아 동봉했습니다. 생성 조건과 SHA256은 `data/dataset_metadata.json`에 있습니다.

## 결과와 검증

| 평가 | 실제 결과 |
|---|---:|
| 시험 온도장 RMSE | 0.659641 K |
| 시험 온도장 MAE | 0.493079 K |
| 시험 온도장 R² | 0.997678 |
| 시험 최고 온도 R² | 0.995977 |
| 시험 최고 온도 MAE | 0.520004 K |
| 학습 평균 온도 지도 기준 RMSE | 8.488906 K |
| 에너지 보존 상대오차 | 5.279e-15 |
| 별도 CG 계산과 최대 차이 | 3.065e-11 K |
| 자동미분과 중앙차분 상대오차 | 1.379e-10 |

R²는 시험 배치의 모든 온도 격자값을 모아 계산한 결정계수입니다. 최고 온도 산점도의 R²는 배치별 최대값만 사용하므로 별도 값입니다. 둘 다 실물 제품의 정확도 비율을 의미하지 않습니다.

배치 검증에는 학습 격자32×32보다 촘촘한64×64와96×96 격자를 사용합니다. 같은 지배 방정식과 가정의 수치 검증이며 실측 검증은 아닙니다. 해석해가 있는 별도 시험에서는 격자 간격을 절반으로 줄였을 때 오차가 약4분의1로 줄어 2차 수렴을 확인했습니다.

### 속도와 한계

이 PC의 작은32×32 문제에서 단일 CNN 추론은 0.932 ms, 행렬을 미리 분해한 수치해석은 0.061 ms였습니다. **이번 구현에서는 수치해석이 더 빨랐습니다. CNN이 계산을 가속했다고 주장하지 않습니다.** 이 시간은 모델·행렬 준비와 데이터 생성·학습 비용을 제외한 반복 계산 시간입니다.

CNN 예측을 이용한 배치 개선은 확인했지만 전역 최적을 보장하지 않습니다. 다른 재질·냉각 조건·부품 수·발열 범위에는 그대로 일반화할 수 없습니다. 검증 결과가 좋지 않은 후보는 개선 결과로 채택하면 안 됩니다. 공개 HSLD 적용, 실제 PCB 실측, 재질 변경 학습은 수행하지 않았습니다.

## 결과 파일

- `01_learning_and_test.png`: 학습 검증 오차와 시험 최고 온도 비교.
- `02_worst_test_case.png`: 시험셋에서 RMSE가 가장 큰 배치의 예측 실패 양상.
- `03_layout_optimization.png`: 동일 색 범위의 배치 전후96×96 검증 열 지도.
- `04_trace_and_grid_check.png`: 최적화 과정과 격자 세분화 결과.
- `05_program_graph.png`: 실제 GUI 계산·최적화 점검으로 생성한 화면 내 그래프.
- `06_program_window.png`: 실행 중인 프로그램의 실제 화면 캡처.
- `summary.json`, `test_predictions.csv`, `optimization.json`, `physics_checks.json`: 요약과 원수치.
- `initial_temperature_96.csv`, `optimized_temperature_96.csv`: 정밀 검증 온도 지도.

## AI 활용 내역

ChatGPT Codex를 물리 모델과 실험 설계 검토, Python 코드 초안·오류 수정, 문서 작성에 사용했습니다. 실행 중 Windows 수치 라이브러리 충돌을 발견해 프로젝트 전용 pip 패키지 환경으로 수정했습니다. 코드의 타당성은 해석해 수렴, 열수지, 별도 CG, 자동미분/차분 일치, 미사용 시험 배치, 정밀 격자, GUI 실행 검사를 통해 확인했습니다. 제출자는 수식과 코드의 대응 및 결과 한계를 직접 설명해야 합니다.

## 개발 환경

Windows 64비트 / Python 3.12.13 / NumPy 2.4.6 / SciPy 1.18.0 / PyTorch 2.15.0+cpu / Matplotlib 3.10.9 / Tkinter. CNN 학습과 추론 모두 CPU에서 실행했습니다.

## 참고 출처

1. 소프트웨어랩(EE370) 2026학년도 2학기 Term Project 안내자료 및 제공 계획서 양식.
2. Zhao et al. Physics-informed Convolutional Neural Networks for Temperature Field Prediction of Heat Source Layout without Labeled Data. https://arxiv.org/abs/2109.12482
3. HSLD 공식 자료(문제 구성 참고): https://shendu-sw.github.io/dataset/p/dataset1-set.html
4. PyTorch Conv2d: https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html
5. SciPy SLSQP: https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html

외부 저장소 코드를 복사하지 않고 이 프로젝트의 소스와 생성기를 작성했습니다. 실제 열해석 결과를 정답으로 하는 지도학습을 사용하므로, 참고 논문의 무라벨 물리 기반 학습을 재현했다고 주장하지 않습니다.

## 포함 파일과 공개 상태

프로그램 구현, 실제 수치 검증, 계획서, 발표자료, 대본을 포함합니다. 발표 영상은 이 묶음에 포함하지 않았습니다.

[제출 파일 다운로드](https://github.com/samueli02/thermal-cnn-layout-optimization/releases/latest)에서 `TP_2023110299_KimSamuel.zip`을 받을 수 있습니다. GitHub 첨부파일은 영문 이름을 사용하므로 제출 전 파일명을 `TP_2023110299_김사무엘.zip`으로 바꾸세요. 저장소는 소스와 문서, 데이터, 학습 모델 및 결과를 포함하며 실행본은 Releases에서 별도로 제공합니다.

- GitHub 저장소 URL: https://github.com/samueli02/thermal-cnn-layout-optimization
- `slides/발표자료_2023110299_김사무엘.pptx`: 편집 가능한 12장 발표자료. 같은 내용의 Word와 제출 형식의 `slides/발표자료.pdf`도 함께 제공합니다.
- `video/발표대본_2023110299_김사무엘.docx` 및 `video/script.txt`: 슬라이드별 대본. 시연40초를 포함한 목표5분 대본입니다.
- 발표 영상 파일은 미포함입니다.
- 제출 ZIP에는 안내서에 따라 `src/` 소스코드를 넣고 실행파일·빌드폴더는 제외합니다. 편의용 Windows 실행본은 별도로 제공합니다.
