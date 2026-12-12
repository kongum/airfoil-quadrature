# airfoil-quadrature

NACA 4자리 익형(과 타원)의 **넓이, 둘레, 도심, 2차 모멘트**를 여러 수치적분 방법으로 계산하고,
방법마다 오차가 함수 평가 횟수에 따라 어떻게 줄어드는지 비교하는 프로젝트입니다.
과제 설명은 `Readme.pdf`에 있습니다.

## 구성

```
naca/        라이브러리 (적분 규칙, 형상, 기하량, 몬테카를로, 수렴 분석 도구)
tests/       naca 모듈 검증 스크립트 (verify_*.py)
analysis/    실험 스크립트 E08–E14
figures/     실험이 만드는 그림(PDF)과 표(TeX)
output/      run_all.py가 저장하는 각 스크립트의 출력(txt)
legacy/      이전 버전 스크립트 (E4–E6), 현재 코드에서는 쓰지 않음
run_all.py   tests/와 analysis/의 스크립트를 모두 실행
```

### `naca/` 모듈

| 모듈 | 단계 | 내용 |
|---|---|---|
| `quadrature.py` | E5 | 적분 규칙: 사다리꼴, Simpson, Romberg, 적응 Simpson, Gauss–Legendre (함수 형태와 데이터 형태) |
| `spline.py` | E5 | 3차 스플라인(Thomas 알고리즘으로 직접 구현)과 스플라인 적분 |
| `shapes.py` | E4 | NACA 4자리 단면과 타원. 공통 곡선 인터페이스 `point`, `d_point`, `period`, `corners` |
| `geometry.py` | E6 | 넓이, 도심, 2차 모멘트, 둘레. 그래프 형태, 닫힌 곡선 형태, 점 데이터 형태 |
| `montecarlo.py` | E7 | 점의 다각형 포함 판정(ray casting), hit-or-miss 넓이 추정 |
| `reference.py` | | 기준값 (정확값 또는 `Readme.pdf`의 확인용 값) |
| `study.py` | | 수렴 분석 도구: `Counter`, `counted`, `convergence_study`, 기울기와 수렴률 추정, 그림 함수 |

모듈은 위 표의 위쪽 모듈만 import합니다.
- `geometry`의 적분 함수는 `rule="trapezoid" | "simpson" | "romberg" | "adaptive" | "gauss"`처럼 규칙을 이름으로 받습니다.
- `study`는 matplotlib을 import하지 않습니다. 그림 함수는 넘겨받은 `Axes`만 씁니다.

## 실험 (`analysis/`)

| 실험 | 내용 | 결과 파일 |
|---|---|---|
| E08 | NACA 0012 넓이: 규칙별 수렴. 변수 x와 치환 x = s² 비교, Romberg 외삽이 실패하는 이유 | `Figure_E08.pdf` |
| E09 | NACA 0012 둘레: 치환한 적분의 수렴, 치환하지 않은 적분에서 적응 Simpson의 노드 분포 | `Figure_E09.pdf` |
| E10 | 닫힌 곡선 형태: 타원은 지수 수렴, 익형은 모서리 때문에 대수 수렴. 모서리에서 쪼갠 Gauss는 지수 수렴 | `Figure_E10.pdf` |
| E11 | 점 데이터(균일 간격, 코사인 간격)로 계산한 넓이와 둘레: 신발끈 공식, Simpson, 스플라인 | `Figure_E11.pdf` |
| E12 | 측정 잡음이 있는 점 데이터: 넓이와 둘레의 편향, 표준편차 | `Table_E12.tex` |
| E13 | 몬테카를로 넓이(NACA 2412): RMS 오차, 신뢰구간 포함률, 결정론적 방법과 비교 | `Figure_E13.pdf` |
| E14 | NACA 0012, 2412의 기하량 정리표: 쪼갠 Gauss, 다각형, 몬테카를로와 각 값의 신뢰 자릿수 | `Table_E14.tex` |

`figures/Figure_E04.pdf`는 `tests/verify_shapes.py`가 만드는 형상 그림입니다.

## 실행

필요한 것: Python 3.10 이상, numpy, matplotlib (Python 3.13.2, numpy 2.2.5, matplotlib 3.10.1에서 확인).

프로젝트 루트에서 실행합니다.

```bash
# 전체 실행: output/<폴더>/<이름>.txt 와 figures/ 를 새로 만듦
python3 run_all.py

# 스크립트 하나만 실행
python3 -m tests.verify_quadrature
python3 -m analysis.E10
```

- `run_all.py`는 시작할 때 `output/`을 지우고 다시 만듭니다.
- 전체 실행은 약 4–5분 걸립니다. 대부분은 E11의 균일 간격 계산(n 최대 약 1천만)이고, 이때 메모리를 약 3.6 GB 씁니다.
- 그림 PDF는 실행할 때마다 생성 시각(`CreationDate`)만 바뀝니다.

## 검증 (`tests/`)

| 스크립트 | 확인하는 것 |
|---|---|
| `verify_shapes.py` | NACA 식 (1)–(3), 균일/코사인 간격 점, 타원 |
| `verify_quadrature.py` | 각 규칙으로 ∫₀¹ eˣ dx 계산, Gauss–Legendre 노드와 가중치를 표(Abramowitz & Stegun)와 비교, 2n − 1차 다항식 정확성 |
| `verify_geometry.py` | NACA 0012와 타원에서 그래프 형태와 닫힌 곡선 형태 비교 |
| `verify_montecarlo.py` | 포함 판정(정사각형, L자 다각형), hit-or-miss의 RMS와 95 % 신뢰구간 포함률, 층화 추출 |

타입 검사: `python3 -m mypy naca/`
