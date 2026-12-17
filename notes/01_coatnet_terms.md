# 01. CoAtNet 용어 정리 (6.26)

논문: *CoAtNet: Marrying Convolution and Attention for All Data Sizes* (Dai et al., 2021)
첫 회차 과제는 논문을 읽기 전에 모르는 용어를 한 줄씩 풀어 두는 것이었다. 이 모델은 이후 WaferAI(웨이퍼 결함 분류)의 백본이 됐다.

## 큰 틀
| 용어 | 정리 |
|---|---|
| Marrying Convolution | 공식 용어는 아니다. 합성곱 특징과 다른 특징(여기서는 어텐션)을 융합한다는 비형식적 표현 |
| Convolution | 이미지·음성·시계열에서 지역 특징을 뽑고 공간 패턴을 학습하는 핵심 연산. CNN의 기본 연산 |
| Transformer | 멀티 헤드 어텐션 기반 딥러닝 구조 |
| ViT | NLP의 Transformer를 구조를 크게 바꾸지 않고 비전에 적용. 확장성이 좋고 대규모 학습에 강하지만 CNN보다 데이터가 많이 필요하다 |
| vanilla Transformer layer | MSA + Add & LayerNorm(×2) + FFN + Residual. ViT·LLaMA·GPT의 뼈대 |
| ConvNet | 합성곱 기반 신경망. 입력의 구조적 특성을 유지하면서 특징을 추출 |

## 모델 성질
| 용어 | 정리 |
|---|---|
| capacity | 모델이 얼마나 복잡한 함수를 근사할 수 있는지(표현 능력) |
| inductive bias | 보지 않은 데이터에도 일반화하도록 미리 넣어 둔 가정·제약 |
| receptive field | 출력 한 픽셀이 영향을 받는 입력 영역 |
| generalization | 학습한 내용을 새 데이터에 적용하는 능력 (과적합 ↔ 과소적합) |
| efficiency | 계산·메모리·에너지를 적게 쓰며 목표를 달성하는 능력 |
| translation equivariance | 입력이 이동하면 출력도 같은 만큼 이동하는 성질 |

## 블록과 연산
| 용어 | 정리 |
|---|---|
| Depthwise convolution | 채널별로 따로 합성곱. 연산량·파라미터를 크게 줄이는 경량화 기법 |
| MBConv block | inverted bottleneck + depthwise conv + SE 모듈을 결합한 블록 (MobileNetV2 계열) |
| inverted bottleneck | 좁음 → 넓음(확장) → 좁음. 기존 보틀넥(넓음 → 좁음 → 넓음)의 반대 |
| 4x-wide hidden state | FFN 내부 차원을 입력의 4배로 두는 설계 |
| FFN | 토큰마다 독립적으로 적용되는 2-layer MLP |
| residual connection | 입력을 출력에 더하는 연결, y = F(x) + x |
| per-dimension | 차원(특징)마다 독립적으로 처리 |
| global convolution kernel | 공간 전체를 덮는 큰 필터. 전역 문맥 학습용 |
| pairwise dot-product attention | query·key 쌍마다 내적해 중요도 가중치를 구하는 방식 |
| relative attention | 절대 위치 대신 토큰 간 상대 위치를 어텐션에 반영 |
| global relative attention | 입력 전체에 상대 위치 어텐션 적용 |
| local attention | 근처 영역에만 어텐션을 계산해 비용을 줄인 방식 |
| linear attention | O(N²) 어텐션을 O(N) 수준으로 줄인 효율화 기법 |
| down-sampling | 공간 해상도를 줄여 계산량을 줄이고 추상 표현을 만드는 연산 |
| convolution stem | 입력을 처음 받는 부분을 합성곱으로 구성. 지역성과 위치 정보 유지에 유리 |
| squeeze-excitation (SE) | 채널별 중요도를 학습해 중요한 채널에 가중치를 주는 채널 어텐션 |

## 학습 관련
| 용어 | 정리 |
|---|---|
| Training loss | 학습 중 예측과 정답의 차이를 수치화한 값 |
| Finetune | 사전학습 모델을 특정 작업에 맞게 추가 학습 |
| Regularization | 과적합을 막고 일반화를 높이는 기법의 총칭 |
| ablation | 구성 요소를 하나씩 빼거나 바꿔 그 요소의 기여를 보는 실험 |

## 자주 나온 기본 용어
- Dense layer = FC layer
- 잠재변수: 직접 관찰·측정할 수 없는 변수
- ~wise: ~별로 따로 수행 (depth-wise = 깊이별, point-wise = 위치별)
- MLP: 퍼셉트론 층을 여러 개 쌓은 신경망
- MSE: 예측과 정답 차이의 제곱 평균. 작을수록 오차가 작다
