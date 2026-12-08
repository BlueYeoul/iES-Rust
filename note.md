# iES-Rust 연구 중간 기록

2026년 12월 8일 · 작업 중단 시점

**출력 변화로 여러 변이의 조합을 고르는 방법을 Rust에 구현했다.** 작은 이미지 분류 실험에서는 같은 횟수의 순전파를 쓴 순차 ES보다 평균 검증 성능이 높았다. **동일 아키텍처의 실수 가중치 역전파 비교는 아직 실행하지 않았다.** 따라서 역전파 대비 성능이나 학습 효율의 우위는 판단할 수 없다.

## 1. 연구 목적과 범위

출발점은 [역전파 없는 학습 연구](https://arxiv.org/abs/2509.24372)였다. 언어 모델, 셰익스피어 문자 예측, 삼진 가중치, 무손실 코덱을 탐색하다가 실수·정수·삼진에 공통으로 적용할 수 있는 최적화 방법을 검증하는 방향으로 범위를 잡았다. 현재 저장소의 주된 결과는 소형 신경망 실험이다. 대규모 언어 모델이나 코덱에서 이번 방법의 우위를 검증한 단계는 아니다.

- Rust가 모델 순전파, 후보 생성, 조합 점수 계산 및 선택을 담당한다. Python은 PyTorch의 텐서와 모듈 인터페이스를 이용해 실험을 구성한다.
- Linear, CNN, RNN, GRU, LSTM, Transformer, Mamba-1, Mamba-2, Mamba-3 SISO와 MIMO를 구현했다. Mamba의 시간 간격, 감쇠, 게이트, 회전 및 캐시를 공식 참조식과 대조했다.
- [모듈 검증 기록](NN.ko.md)에 공식 Mamba 참조 코드 13개 구성 × 시드 3개 비교, 수치 오차와 허용치 변경을 기록했다. GPU 커널 자체는 검증하지 않았다.
- Mamba-3 SISO에서 초기 상태에 준 차이가 128스텝 뒤 공식 초기화에서는 중앙값 45.59% 남았다. 시간 간격 편향을 0으로 바꾸면 계산 정밀도 안에서 사라졌다. 이 수치는 학습 전 상태의 지속성을 측정한다. [원자료](results/nn_retention.json)
- 이전 CNN 실험에서 후보별 출력층 재조정이 실수 모델에서도 유리했다. 정규화 강도를 사후에 조정했으므로 후속 연구와 구분한다. [실수·삼진 비교](PRECISION.ko.md) · [초기 연구 노트](RESEARCH.ko.md)

## 2. 이번에 만든 탐색 방법

[기존 ES](crates/core/src/search.rs)는 부모와 두 변형의 손실을 비교한다. 이번 [Rust 구현](crates/core/src/behavior.rs)은 각 변형의 손실과 출력 변화를 함께 기록하고, 동시에 적용할 변형을 고른다. [한쪽 방향을 측정하는 후속 구현](crates/core/src/behavior/rays.rs)과 [Python API](python/ies_rust/optim.py)를 추가했다.

1. **초기 방식**은 좌표가 겹치지 않는 6개 묶음에서 두 변형씩 측정한다. 부모를 포함해 13회 실행하고, 묶음마다 유지 또는 두 변형 중 하나를 선택하는 729개 조합을 계산한다. 여러 묶음을 바꾸는 후보 중 두 개를 실제로 평가한다.
2. **후속 방식**은 묶음을 12개로 늘리고 각 묶음에서 한 방향만 측정한다. 실수와 정수 격자 내부에서는 반대 방향을 추정한다. 정수 경계에서는 안쪽 한 칸의 반응으로 두 칸 이동을 추정한다. 허용값을 벗어나는 이동은 제외한다.
3. 후속 방식은 좌표별로 앞뒤 두 번 탐색한다. 첫 후보는 방문한 조합에서 예측 손실이 가장 낮은 것을 고른다. 두 번째는 측정한 방향만 합친 별도 후보로 잡는다. 선택적으로 CNN 특징, Transformer 표현, 순환망의 은닉 상태 또는 Mamba의 SSM 상태를 받아 두 번째 후보의 예상 변화를 제한한다.
4. 두 방식 모두 부모 1회, 개별 변이 12회, 조합 검증 2회로 한 라운드에 15회 실행한다. 실제로 측정한 손실만 최종 선택에 쓴다. 동점이면 부모를 우선한다. 역전파를 쓰지 않는다.

### 조합 점수가 성립하는 조건

출력 z에서 손실을 L(z) = Φ(z) − ⟨b,z⟩ + c 로 쓸 수 있다고 하자. 교차엔트로피의 Φ는 클래스별 log-sum-exp의 배치 평균이고, 평균제곱오차의 Φ는 출력 제곱의 평균이다. 부모 출력 z₀, 변이별 출력 zᵢ, 변이 계수 aᵢ로 다음을 계산한다.

```text
ẑ = z₀ + Σ aᵢ (zᵢ − z₀)
L̂ = Φ(ẑ) + L₀ − Φ(z₀) + Σ aᵢ [(Lᵢ − Φ(zᵢ)) − (L₀ − Φ(z₀))]
```

같은 배치에서 손실의 선형 부분이 소거되므로 탐색기에 정답을 별도로 넘길 필요가 없다. 손실을 측정할 때는 정답이 필요하다. 출력 변화가 가산적이면 이 식은 정확하다. 비선형 네트워크에서는 근사식이다. 한쪽 방향 방식은 조합 전체의 최적해를 보장하지 않는다.

선형 출력 예제에서 729개 조합 × 2가지 탐색 × 3가지 가중치 조건 × 2가지 손실을 전수검사했다. 총 8,748건의 최대 절대 오차는 약 7.11 × 10⁻¹⁵였다. [Rust 테스트](crates/core/src/behavior.rs) · [Python 테스트](tests/test_behavior.py)

### Python 사용법

```python
import torch
from ies_rust import nn, optim

torch.manual_seed(11)
model = nn.Sequential(nn.Linear(12, 16), nn.Tanh(), nn.Linear(16, 4)).eval()
x = torch.randn(32, 12)
y = torch.arange(32) % 4
loss = nn.CrossEntropyLoss()
opt = optim.BehaviorES(
    model.parameters(), rule="ce", one_sided=True,
    blocks=6, edits=4, radius=0.12, levels=0, seed=11,
)

def objective():
    logits = model(x)
    return loss(logits, y), logits

opt.step(objective)
print(opt.last)
```

`levels=0`은 실수, 1은 삼진, 3은 −3부터 3까지의 7단계 정수 코드다. 양수로 설정하면 생성 시 모델을 텐서별 고정 스케일의 격자에 투영한다. 순전파는 부동소수점 계산이다. `rule="ce"`는 클래스 축이 마지막인 원본 로짓, `rule="mse"`는 원본 예측값을 받는다. 같은 배치에서 외부 상태를 바꾸지 않는 목적 함수를 사용한다.

## 3. 실험 결과

10개 모델 × 3개 가중치 조건 × 시드 10개를 이미지 데이터셋별로 비교했다. 학습 1,280장, 검증 1,000장, 입력 7×7, 배치 20, 64라운드, 기본 예산 960회 순전파다. 순차 ES는 같은 배치 안에서 부모의 손실을 재사용해 7쌍을 차례로 비교한다. 아래 수치는 검증 정확도이며 공식 테스트 점수는 아니다.

| 데이터 | 가중치 | 순차 ES | 한쪽 방향 재조합 | 차이 |
|---|---|---:|---:|---:|
| MNIST | 실수 | 33.13% | 41.58% | +8.45%p |
| MNIST | 7단계 | 27.53% | 32.26% | +4.74%p |
| MNIST | 삼진 | 23.36% | 26.41% | +3.05%p |
| Fashion-MNIST | 실수 | 38.96% | 47.14% | +8.18%p |
| Fashion-MNIST | 7단계 | 34.33% | 38.81% | +4.49%p |
| Fashion-MNIST | 삼진 | 33.80% | 35.19% | +1.39%p |

![모델별 검증 정확도 변화](results/behavior.svg)

- **첫 실험 1,500회**에서 양쪽 방향 재조합은 단순 손실 합산보다 평균 교차엔트로피가 0.0168 낮았다. 순차 ES보다는 0.0070 높았다. 이 실패를 확인한 후 한쪽 방향 방법을 설계했다. [설계](experiments/behavior-plan.md) · [집계](results/behavior.json) · [원자료](results/behavior.jsonl)
- **후속 실험 1,840회**에서 MNIST 평균 정확도는 28.01%에서 33.42%로 올랐다. 순차 ES 대비 교차엔트로피 감소량은 0.1143, 시드 기준 95% 구간은 [0.1062, 0.1223]이었다. 새 시드를 썼고 검증 이미지는 재사용했다. [설계](experiments/behavior-followup.md) · [집계](results/behavior_rays.json) · [원자료](results/behavior_rays.jsonl)
- **Fashion-MNIST 1,500회**에서 평균 정확도는 35.70%에서 40.38%로 올랐다. 교차엔트로피 감소량은 0.1487, 95% 구간은 [0.1324, 0.1665]였다. 순차 ES에 1,216회 평가를 허용하면 37.58%였다. [설계](experiments/behavior-transfer.md) · [집계](results/behavior_transfer.json) · [원자료](results/behavior_transfer.jsonl)
- 두 이미지 데이터셋의 60개 조건에서 시드 평균 교차엔트로피가 모두 감소했고 정확도는 56개에서 올랐다. 정확도가 하락한 조건은 삼진 MNIST CNN, 삼진 Fashion-MNIST Linear·Mamba-2·Mamba-3 SISO다. 같은 평가 횟수에서 한쪽 방향 방식의 평균 실행 시간은 순차 ES보다 약 8% 길었다.
- **표시된 기호 회상**은 네 종류의 기호를 두 번씩 넣고 표시된 하나를 마지막 위치에서 맞히는 소형 과제다. 실수 4개 모델 평균 정확도는 순차 ES 43.71%, 한쪽 방향 재조합 51.83%, 상태까지 활용하면 53.83%였다. Mamba-2는 약 25%로 우연 수준에 머물렀다. 내부 상태를 추가한 방식은 MNIST 평균에서 이득이 없었다.
- 실험 전체 4,840회를 배포용 wheel로 재실행했다. 실행 시간을 제외하고 초기·최종 가중치 해시와 모든 기록이 일치했다. 신뢰구간은 시드 변동만 반영한다. 반복 사용한 검증 예제, 작은 모델과 짧은 학습 예산 때문에 일반적인 우위를 주장할 수 없다.

## 4. 다음 주 비교와 현재 중단 지점

**마지막 사용자 지시대로 역전파 비교는 실수 가중치에만 적용한다.** 정수·삼진은 ES 내부 비교로만 유지한다. STE 실험은 계획에 없다.

- [주 비교 설계](experiments/backprop-plan.md)를 로컬 커밋 `06fae6a`에 저장했다. 실수 이미지 20개 조건과 기호 회상 4개 조건에서 아키텍처, 초기 가중치, 배치 순서를 맞춘다.
- 별도 보정 데이터에서 ES 반경과 AdamW 학습률을 각각 4개 값으로 비교하고, 새 시드 10개에서 최종 평가한다. AdamW 64회 갱신은 동일한 데이터 1회 통과, 320회 갱신은 역전파 포함 1회를 순전파 3회로 가정한 근사 예산이다. 실제 연산량과 시간도 별도로 기록해야 한다.
- [Rust 역전파 테이프 초안](drafts/backprop/tape.rs)만 작성했다. 빌드에서 분리했고 아직 검증하지 않았다. 아키텍처별 연결, 유한차분·PyTorch 기울기 대조, AdamW 구현과 학습, 결과 분석은 남아 있다. **역전파 대비 승패는 미정이다.**
- 관련 선행연구로 [STP](https://arxiv.org/abs/1902.03591), [Safe Mutations](https://arxiv.org/abs/1712.06563), [DFO-LS](https://arxiv.org/abs/1804.00154), [Task Arithmetic in the Tangent Space](https://arxiv.org/abs/2305.12827)를 확인했다. 이번 연구의 차별화 후보는 측정한 출력과 손실로 허용 가능한 가중치 조합을 평가하고 실제 순전파로 검증하는 방식이다. 학술적 최초성은 확정하지 않았다.

## 5. 저장 위치와 재현

작업 저장소는 `iES-Rust`다. 공개 GitHub에 마지막으로 푸시한 커밋은 [cd72b0a](https://github.com/BlueYeoul/iES-Rust/commit/cd72b0a87937a0eb6c48e7d648f2151f66d5f82e)다. 이후의 탐색 알고리즘, 실험, 역전파 비교 계획과 이 기록은 **로컬에만 저장**했다. 현재 실행 중인 학습은 없다.

```sh
uv sync --locked --extra nn
cargo test --locked --release -p ies-core
uv run --locked --extra nn pytest -q
uv run --locked --extra nn python experiments/verify_behavior.py
```

전체 재실행은 [실험 실행기](experiments/behavior.py)에 서로 다른 출력 디렉터리를 넘겨 기본 모드, `--followup`, `--transfer` 순서로 수행한다. 디렉터리 이름을 각각 `initial`, `followup`, `transfer`로 두면 [검증기](experiments/verify_behavior.py)에 `--replay`로 상위 디렉터리를 지정할 수 있다. 기존 로컬 재실행 위치는 `runs/replay.2fAoup`다. 중간 오류가 발생한 `runs/behavior-v3`는 집계에 사용하지 않았다.
