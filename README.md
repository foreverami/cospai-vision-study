# CosPAi 비전 모델 스터디 → SE 블록 오토인코더 실험

2025년 여름방학(6.26–8.12) CosPAi Lab 학부연구생 세미나(5인)에서 공부한 기록과 코드입니다.
CNN 기초에서 시작해 CoAtNet·SENet·DINOv2를 읽고, 마지막에 "SE 블록을 오토인코더에 붙이면 복원이 좋아질까"라는 아이디어를 직접 실험했습니다.
노션에 회차별로 적어 둔 내용을 옮기고, 다시 읽으면서 틀린 해석과 실험의 한계를 덧붙였습니다.

## 진행 순서
| 날짜 | 주제 | 기록 | 코드 |
|---|---|---|---|
| 6.26 | CoAtNet 논문 용어 | [01_coatnet_terms](notes/01_coatnet_terms.md) | |
| 7.10 | 어텐션, CNN 계보 (LeNet → ResNet → SENet) | [02_attention_and_cnn_lineage](notes/02_attention_and_cnn_lineage.md) | |
| 7.13 | SENet 수식 분석, 시각화 | [03_senet](notes/03_senet.md) | [senet_visualization.py](code/senet_visualization.py) |
| 7.24 | 해커톤: DINO·DINOv2 (3~8절) | [04_dino_dinov2](notes/04_dino_dinov2.md) | |
| 7.31 | 오토인코더, 참고문헌 정리 | [05_autoencoder](notes/05_autoencoder.md) | [mnist_autoencoder_visualizer.py](code/mnist_autoencoder_visualizer.py) |
| 8.12~ | 아이디어: 통계 기반 SE 블록 + 오토인코더 | [06_se_block_autoencoder](notes/06_se_block_autoencoder.md) | [notebooks/](notebooks/) |

## 핵심 결과
FashionMNIST 테스트셋 10,000장, 입력에 σ=0.2 노이즈를 넣고 깨끗한 원본과 비교했습니다.

| 모델 | 학습 조건 | 에폭 | PSNR | SSIM | MSE |
|---|---|---|---|---|---|
| 기존 AE | 노이즈 | 150 | 17.51 | 0.620 | 0.0211 |
| SE AE | 노이즈 | 150 | **20.49** | **0.746** | **0.0108** |
| 기존 AE | 노이즈 제거 | 150 | 14.81 | 0.420 | 0.0368 |
| SE AE | 노이즈 제거 | 150 | **17.91** | **0.611** | **0.0173** |

같은 조건끼리 PSNR이 2.4~3.7 dB 높았습니다. 다만 기준선과 제안 모델의 잠재 차원이 달라(3 vs 64) SE 블록만의 효과라고 말하기 어렵고, 재실행 편차도 최대 0.93 dB였습니다. 전체 표와 한계는 [06](notes/06_se_block_autoencoder.md)에 있습니다.
이 실험은 이후 SE 블록 오토인코더 논문 초안(1저자)으로 이어졌습니다.

## 구성
```
notes/       회차별 공부 기록 (01~06)
code/        세미나에서 돌린 시각화 코드 (SENet: PyTorch, 오토인코더: Keras)
notebooks/   SE 블록 오토인코더 실험 (Colab에서 실행, 출력 포함)
figures/     오토인코더 시각화 결과, DINO 구조 손필기
```

## 실행
```bash
pip install -r requirements.txt
python code/mnist_autoencoder_visualizer.py
python code/senet_visualization.py <이미지 경로>
```
노트북은 Colab 기준입니다. 첫 실행 때 FashionMNIST를 `./.data/`에 내려받습니다.

## 원본에서 바꾼 것
- 노션 코드 블록을 옮기면서 들여쓰기를 복원하고, 쓰지 않는 import(seaborn, TSNE, resnet50 등)를 지웠습니다. SENet 코드의 이미지 경로는 실행 인자로 바꿨습니다.
- 노트북은 Colab 메타데이터만 지우고 셀과 출력은 그대로 두었습니다. 맨 앞에 설명 셀을 하나씩 추가했습니다.

## 출처
- 기준선 노트북의 학습 셀은 [keon/3-min-pytorch](https://github.com/keon/3-min-pytorch) (MIT)의 잡음 제거 오토인코더 예제입니다. [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
- 함께 공부한 팀원의 기록과 팀 논문 원고는 넣지 않았습니다.
