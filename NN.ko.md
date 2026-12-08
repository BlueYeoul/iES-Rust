# Rust 신경망 모듈과 검증 기록

`ies_rust.nn`은 CPU에서 역전파 없이 모델을 조합하고 평가한다. PyTorch가 텐서, 파라미터 등록, 초기 난수, 모듈 조합과 체크포인트 형식을 맡는다. [Rust 커널](crates/core/src/nn)은 합성곱, 행렬 연산, 활성화, 정규화, 어텐션, 순환 상태 갱신과 손실 계산을 수행한다. [Python 모듈](python/ies_rust/nn)이 이를 연결한다.

```sh
uv sync --locked --extra nn
uv run --locked --extra nn pytest -q
cargo test --locked --release -p ies-core
```

## 조합과 상태

```python
import torch
from ies_rust import nn, optim

torch.manual_seed(7)
cnn = nn.Sequential(
    nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(), nn.Linear(8 * 14 * 14, 10),
)
images = torch.randn(4, 1, 28, 28)
labels = torch.tensor([1, 2, 3, 4])
loss = nn.CrossEntropyLoss()
es = optim.ES(cnn.parameters(), radius=0.05, edits=64, seed=7)
value = es.step(lambda: loss(cnn(images), labels))

x = torch.randn(2, 17, 16)
rnn = nn.LSTM(16, 8, num_layers=2, bidirectional=True, batch_first=True)
y, (h, c) = rnn(x)

layer = nn.TransformerEncoderLayer(16, 4, 32, batch_first=True)
encoder = nn.TransformerEncoder(layer, num_layers=2).eval()
encoded = encoder(x, is_causal=True)

m = nn.Mamba3(16, d_state=8, headdim=4, is_mimo=True, mimo_rank=2)
prefix, cache = m(x[:, :-1], return_state=True)
last, new_cache = m.step(x[:, -1], cache)
torch.testing.assert_close(last, m(x)[:, -1], atol=2e-5, rtol=5e-6)
```

각 모듈은 `torch.nn.Module`이므로 `state_dict()`, `load_state_dict()`, `named_parameters()`, `.eval()` 및 `.double()`을 쓸 수 있다. 기본 파라미터에는 기울기가 없다. [ES](python/ies_rust/optim.py)는 부모와 서로 반대인 두 후보를 같은 Torch CPU 난수 상태에서 평가하고 손실이 가장 낮은 가중치를 복사한다. 동점에서는 부모를 유지한다. 목적 함수는 고정 배치에서 외부 상태를 바꾸지 않도록 작성한다. 외부에서 체크포인트를 불러오면 ES도 새로 만든다.

| 모듈 | 지원 범위 |
|---|---|
| Linear, Embedding, LayerNorm, RMSNorm | 마지막 차원 투영, 정수 인덱스 조회, 정규화 |
| Conv2d, MaxPool2d | CHW 또는 NCHW, 그룹·깊이별 합성곱, 수치형 영 패딩, stride, dilation, 내림 풀링 |
| RNN, GRU, LSTM | 단일·다층, 양방향, 초기 상태, 배치 없는 입력, 기본 순서 T×B×D, `batch_first=True` 지원 |
| MultiheadAttention | 자기·교차 어텐션, 서로 다른 K/V 폭, 인과·패딩·불리언·가산 마스크 |
| TransformerEncoder, TransformerDecoder, Transformer | 사전·사후 정규화, ReLU·GELU, 인코더와 디코더의 스택 구성. 위치 정보는 호출자가 제공 |
| Mamba 또는 Mamba1, Mamba2, Mamba3 | B×T×D 입력, B×D 단일 스텝, 명시적 캐시. Mamba-2는 전체 내부 폭에 SSD 적용. Mamba-3은 SISO 및 MIMO |
| CrossEntropyLoss, MSELoss | 정수 클래스 인덱스 또는 동일한 크기의 회귀 대상, mean·sum·none |

Mamba는 믹서 단위다. 잔차 연결과 외부 정규화는 모델을 만들 때 선택한다. `m(x, state, return_state=True)`는 입력 상태를 수정하지 않는다. Mamba-1과 2의 캐시는 합성곱 이력과 SSM 상태로 구성된다. Mamba-3은 누적 위상, SSM 상태, 회전한 K, 투영한 V를 저장한다. K와 V는 각각 B×H×R×N, B×H×R×P 형태로 공식 MIMO 테스트의 순환 참조식에 맞췄다. 공식 GPU 디코더의 캐시를 직접 불러오는 형식과는 차이가 있다.

## Mamba 초기화와 참조 구현

세 모델 모두 기본적으로 0.001에서 0.1 사이의 시간 간격을 로그 균등 분포에서 뽑고, 하한을 적용한 다음 역 softplus로 편향을 저장한다. 이 값은 입력 기여분을 더하기 전의 기준 간격이다. 모든 편향을 일괄적으로 0으로 만드는 초기화는 이 설정을 지운다.

| 근거 | 구현한 특징 |
|---|---|
| [Mamba §3.6](https://arxiv.org/pdf/2312.00752) · [코드](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/modules/mamba_simple.py) | S4D-Real의 A = −1, …, −N, D = 1, 저랭크 시간 투영과 인과 깊이별 합성곱 |
| [Mamba-2 §7](https://arxiv.org/pdf/2405.21060) · [코드](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/modules/mamba2.py) | 헤드별 감쇠 크기를 1–16에서 균등 추출한 후 로그 저장, 그룹별 B/C, 게이트 전후 RMSNorm |
| [Mamba-3 §3](https://arxiv.org/pdf/2603.15569) · [코드](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/modules/mamba3.py) | 입력 의존 감쇠와 하한, 이전·현재 입력의 지수 사다리꼴 갱신, 누적 회전, B/C 정규화 후 1로 초기화한 편향. MIMO의 X·출력 계수는 1/R, Z 계수는 1 |

[검증 스크립트](experiments/verify_mamba.py)는 고정 커밋에서 필요한 클래스와 함수 정의만 읽는다. Mamba-1과 2는 공식 `step()`의 PyTorch 경로로 실행한다. Mamba-3은 공식 `forward()`가 호출하는 가속 커널을 저장소의 [SISO](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/tests/ops/triton/test_mamba3_siso.py) 및 [MIMO](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/tests/ops/tilelang/test_mamba3_mimo.py) 순환 참조 함수에 연결했다. 정규화도 공식 PyTorch 참조식으로 계산한다. CUDA, Triton 및 TileLang 커널 자체의 일치 여부는 측정하지 않았다.

```sh
git clone --no-checkout https://github.com/state-spaces/mamba.git target/reference/mamba
uv run --locked --extra nn --group reference python experiments/verify_mamba.py
uv run --locked --extra nn python experiments/nn_retention.py
uv run --locked --extra nn python experiments/nn_smoke.py
```

## 수치 검증

[원본 결과](results/mamba_parity.json)는 PyTorch 2.15.0 CPU float32에서 13개 구성과 시드 10·23·91을 조합한 39회 비교를 담는다. 각 실행은 배치 2, 길이 67이다. 기본 설정을 쓰는 폭 64와 작은 변형을 둔 폭 16을 포함한다. 동일한 시드로 초기화한 모든 파라미터를 대조한 후 공식 가중치를 엄격하게 불러와 순전파를 비교했다. 시드 91에서는 상수 계수의 배치 오류도 검출하도록 공식 파라미터에 표준편차 0.07의 정규 잡음을 더했다.

| 비교 대상 | 최대 절대 오차 |
|---|---:|
| 초기 파라미터 | 4.77 × 10⁻⁷ |
| 출력 | 2.67 × 10⁻⁵ |
| 최종 캐시 | 8.70 × 10⁻⁶ |
| 17번째 토큰에서 잘라 재개한 결과와 일괄 실행의 출력·캐시 | 1.91 × 10⁻⁶ |

초기 검사에서 Mamba-3 기본 SISO의 시드 91 출력 8,576개 중 9개가 절대 오차 2 × 10⁻⁵를 초과했다. 최대 오차 위치의 기준값은 −40.44였고, 9개에서 가장 큰 상대 오차는 3.08 × 10⁻⁶였다. 이를 확인한 뒤 출력 기준을 `abs(error) <= 2e-5 + 5e-6 * abs(reference)`로 변경했다. 이 기준에서 39회가 모두 통과했다. JSON에는 기존 기준의 초과 건수도 남겼다. 초기 파라미터, 최종 캐시, 분할 실행의 절대 허용치는 각각 1.5 × 10⁻⁶, 3 × 10⁻⁵, 2 × 10⁻⁵다.

[일반 모듈 테스트](tests/test_nn.py)는 PyTorch와 가중치를 공유하고 float64에서 절대·상대 허용치 각각 2 × 10⁻¹¹로 출력과 순환 상태를 비교한다. 별도로 Mamba-2의 그룹별 SSD를 밀집 행렬로 계산하고, Mamba 계열은 0이 아닌 초기 상태에서 단일 스텝과 일괄 실행을 대조한다.

## 시간 간격 편향과 상태 유지

[초기화 실험](experiments/nn_retention.py)은 각 모델의 SSM 초기 상태 한쪽에만 무작위 차이를 넣고 두 경로에 똑같은 입력을 주었다. 각 시점의 상태 차이의 프로베니우스 노름을 최초 차이의 노름으로 나눴다. 다른 모든 파라미터와 입력을 고정한 채 시간 간격 편향만 0으로 바꿔 반복했다. 배치 8, 폭 16, 상태 차원 8, float64, 5개 시드의 [중앙값](results/nn_retention.json)이다.

| 모델 | 32스텝 공식 초기화 | 32스텝 편향 0 | 128스텝 공식 초기화 | 512스텝 공식 초기화 |
|---|---:|---:|---:|---:|
| Mamba-1 | 0.5019 | 1.09 × 10⁻¹⁰ | 0.2740 | 0.0783 |
| Mamba-2 | 0.3100 | 1.18 × 10⁻¹⁵ | 0.1923 | 0.0322 |
| Mamba-3 SISO | 0.6625 | 5.06 × 10⁻¹⁰ | 0.4559 | 0.1761 |
| Mamba-3 MIMO | 0.6820 | 1.83 × 10⁻¹⁰ | 0.4315 | 0.1388 |

편향을 0으로 두면 입력 기여분이 없을 때 간격이 softplus(0) ≈ 0.693이 되어 상태가 빠르게 감쇠한다. 128스텝부터 이 대조군의 차이는 계산 정밀도 안에서 0이었다. 이 실험이 재는 것은 학습 전 내부 상태의 민감도다. 모델이 데이터를 회상하는 정확도와 장기 의존 과제 성능은 별도 검증이 필요하다.

## MNIST 학습 경로 점검

[실험](experiments/nn_smoke.py)은 체크섬을 검증한 MNIST 학습 분할에서 앞 55,000장 중 클래스별 첫 4장을 학습에, 뒤 5,000장 중 클래스별 첫 40장을 검증에 썼다. 4×4 최대 풀링으로 7×7로 줄였다. 시퀀스 모델은 한 행을 토큰으로 보고 일곱 위치를 모두 분류기에 전달했다. 전체 파라미터를 탐색 대상으로 삼고 매번 약 10%를 반경 0.08 안에서 바꿨다. 시드 11·29·41마다 100회 갱신하고 한 번에 세 후보를 평가했다.

[30회 원시 결과](results/nn_smoke.json)에서 모든 학습 교차엔트로피가 감소했다. 검증 정확도는 29회 상승했고 1회는 같았다. 매번 부모를 다시 평가하는 선택 규칙 자체가 고정 학습 배치의 손실 증가를 막는다. 이 소규모 검사는 모델별 ES 연결과 상태 갱신을 확인한다. 전체 MNIST 테스트 점수, 비교 알고리즘 대비 우위, 모델 순위를 뒷받침할 규모는 아니다.

## 범위와 비용

신경망 API는 CPU float32·float64 입력을 받아 연산 경계에서 버퍼를 복사하고 Rust 내부에서는 f64로 계산한다. Torch는 초기 난수와 텐서 배치, 마스크 생성, 요청 시 헤드별 가중치 평균을 처리한다. 현재 구현은 작은 실험의 수치 기준으로 사용한다. GPU, 역전파, 혼합 정밀도 가속, 가변 길이 패킹, LSTM 투영, Mamba-2 부분 폭 MLP, 분산 실행은 지원하지 않는다. 기존 삼진 실험용 API와 이번 실수 모듈의 결과는 구분해서 해석해야 한다.
