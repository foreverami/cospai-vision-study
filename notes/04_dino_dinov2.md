# 04. DINO · DINOv2 (7.24 해커톤)

해커톤에서는 DINOv2 논문을 조별로 나눠 읽었고, 우리 조(4명) 담당은 3~8절(student·teacher 구조)이었다.

![DINO 구조 손필기](../figures/dino_notes.png)

## 기호
- X: 원본 이미지 / X1, X2: X의 서로 다른 증강
- Student: 학습하는 네트워크
- Teacher: Student의 EMA(지수이동평균)로 만든 네트워크, 역전파로 학습하지 않음

## DINO
- Student와 Teacher의 softmax 확률 분포(p1, p2)를 맞추도록 cross-entropy를 계산한다.
- Loss = −p2 · log p1 → Student가 Teacher의 출력을 목표로 학습
- **Centering**: Teacher 출력의 평균을 빼서 출력이 한 곳으로 쏠리는 붕괴(collapse)를 막는다.

## DINOv2에서 달라진 점
- softmax 분포 대신 유사도(cosine similarity) 기반 loss를 쓴다. softmax는 클래스 분포에 맞춰져 있어 범용 특징을 만드는 데는 맞지 않기 때문.
- 붕괴 방지에 centering만 쓰던 DINO와 달리 L2 정규화를 추가해 표현의 균형과 안정성을 높였다.

## CLS 토큰
- Transformer 입력 맨 앞에 붙는 토큰. self-attention으로 모든 패치 정보를 모아 이미지 전체를 대표하는 벡터가 된다.
- DINOv2는 이 CLS 토큰에서 특징을 뽑아 학습한다.

## 흐름
- **Student**: 증강 이미지 X1 → 패치 분할 → 위치 임베딩 → Transformer 인코더 → CLS 토큰
- **Teacher**: 같은 과정 + 정규화(centering) & temperature scaling

## 참고 문헌 (7.31 팀 논문용으로 정리한 목록 + 해커톤 원문)
- A. Dosovitskiy et al., "An image is worth 16x16 words: Transformers for image recognition at scale," arXiv:2010.11929, 2020. — ViT, 패치 토큰화
- H. Touvron et al., "Training data-efficient image transformers & distillation through attention," ICML, 2021, pp. 10347–10357. — 적은 데이터로 ViT 학습, teacher-student 증류
- Z. Liu et al., "Swin transformer: Hierarchical vision transformer using shifted windows," ICCV, 2021, pp. 10012–10022. — ViT 개선
- M. Caron et al., "Emerging properties in self-supervised vision transformers," ICCV, 2021, pp. 9650–9660. — DINO
- M. Oquab et al., "DINOv2: Learning robust visual features without supervision," arXiv:2304.07193, 2023. — 해커톤 원문
