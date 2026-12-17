"""SENet 시각화 — SE 블록이 층마다 어떤 채널을 키우고 줄이는지 본다.

2025 여름 CosPAi 세미나(7.13 SENet 회차)에서 쓴 학습용 코드.
ResNet50 전체가 아니라 "conv + BN + ReLU + SE" 블록을 층마다 쌓은 단순 버전이며,
가중치는 학습하지 않은 초기값이다. 따라서 결과 그림은 SE 블록의 입출력 흐름을
확인하는 용도이고, 학습된 모델의 주목 영역을 뜻하지 않는다.

실행: python senet_visualization.py <이미지 경로>
"""
import sys

import torch
import torch.nn as nn
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import cv2


class SEBlock(nn.Module):
    """Squeeze-and-Excitation Block"""

    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        # Squeeze
        y = self.squeeze(x).view(b, c)
        # Excitation
        y = self.excitation(y).view(b, c, 1, 1)
        # Scale
        return x * y.expand_as(x), y  # 어텐션 가중치도 반환


class SEResNet(nn.Module):
    """SE-ResNet with visualization hooks"""

    def __init__(self, num_classes=1000):
        super(SEResNet, self).__init__()
        # 기본 ResNet50 구조
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # ResNet blocks with SE
        self.layer1 = self._make_layer(64, 64, 3, stride=1)
        self.layer2 = self._make_layer(64*4, 128, 4, stride=2)
        self.layer3 = self._make_layer(128*4, 256, 6, stride=2)
        self.layer4 = self._make_layer(256*4, 512, 3, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512*4, num_classes)

        # 시각화를 위한 저장소
        self.feature_maps = {}
        self.attention_maps = {}

    def _make_layer(self, inplanes, planes, blocks, stride=1):
        layers = []
        # 간단한 버전으로 기본 conv + SE 블록만 구현
        for i in range(blocks):
            layers.append(nn.Conv2d(inplanes if i == 0 else planes*4, planes*4,
                                    kernel_size=3, stride=stride if i == 0 else 1, padding=1))
            layers.append(nn.BatchNorm2d(planes*4))
            layers.append(nn.ReLU(inplace=True))
            layers.append(SEBlock(planes*4))
        return nn.Sequential(*layers)

    def forward(self, x):
        # 초기 conv 층
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        self.feature_maps['conv1'] = x.clone()
        x = self.maxpool(x)

        # 각 SE 블록을 통과하며 특징맵과 어텐션 맵 저장
        x = self._forward_with_visualization(x, self.layer1, 'layer1')
        x = self._forward_with_visualization(x, self.layer2, 'layer2')
        x = self._forward_with_visualization(x, self.layer3, 'layer3')
        x = self._forward_with_visualization(x, self.layer4, 'layer4')

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x

    def _forward_with_visualization(self, x, layer, layer_name):
        for i, module in enumerate(layer):
            if isinstance(module, SEBlock):
                x, attention = module(x)
                self.attention_maps[f'{layer_name}_block_{i//4}_se'] = attention.clone()
            else:
                x = module(x)
        self.feature_maps[layer_name] = x.clone()
        return x


class SENetVisualizer:
    def __init__(self, model):
        self.model = model
        self.model.eval()

    def preprocess_image(self, image_path):
        """이미지 전처리"""
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        image = Image.open(image_path).convert('RGB')
        original_image = np.array(image)
        input_tensor = transform(image).unsqueeze(0)

        return input_tensor, original_image

    def visualize_feature_maps(self, feature_maps, layer_name, num_channels=16):
        """특징맵 시각화"""
        features = feature_maps[layer_name].squeeze(0).cpu().detach().numpy()

        # 채널 수 제한
        channels_to_show = min(num_channels, features.shape[0])

        fig, axes = plt.subplots(4, 4, figsize=(12, 12))
        fig.suptitle(f'Feature Maps - {layer_name}', fontsize=16)

        for i in range(channels_to_show):
            row = i // 4
            col = i % 4

            feature_map = features[i]
            # 정규화
            feature_map = (feature_map - feature_map.min()) / (feature_map.max() - feature_map.min())

            axes[row, col].imshow(feature_map, cmap='viridis')
            axes[row, col].set_title(f'Channel {i}')
            axes[row, col].axis('off')

        # 빈 서브플롯 제거
        for i in range(channels_to_show, 16):
            row = i // 4
            col = i % 4
            axes[row, col].axis('off')

        plt.tight_layout()
        plt.show()

    def visualize_attention_maps(self, attention_maps, attention_name):
        """SE 어텐션 맵 시각화"""
        attention = attention_maps[attention_name].squeeze(0).cpu().detach().numpy()

        # 채널별 어텐션 가중치를 막대그래프로 시각화
        plt.figure(figsize=(15, 5))

        # 서브플롯 1: 어텐션 가중치 막대그래프
        plt.subplot(1, 2, 1)
        channels = np.arange(len(attention))
        plt.bar(channels, attention.flatten())
        plt.title(f'SE Attention Weights - {attention_name}')
        plt.xlabel('Channel')
        plt.ylabel('Attention Weight')
        plt.grid(True, alpha=0.3)

        # 서브플롯 2: 어텐션 가중치 히트맵
        plt.subplot(1, 2, 2)
        attention_2d = attention.reshape(-1, min(16, len(attention)//16 + 1))
        plt.imshow(attention_2d, cmap='hot', aspect='auto')
        plt.title(f'SE Attention Heatmap - {attention_name}')
        plt.xlabel('Channel Group')
        plt.ylabel('Channel')
        plt.colorbar()

        plt.tight_layout()
        plt.show()

    def create_attention_overlay(self, original_image, feature_maps, attention_maps, layer_name):
        """원본 이미지에 어텐션 맵 오버레이"""
        if layer_name not in feature_maps:
            return

        features = feature_maps[layer_name].squeeze(0).cpu().detach().numpy()

        # 해당 레이어의 SE 어텐션 맵 찾기
        attention_key = None
        for key in attention_maps.keys():
            if layer_name in key:
                attention_key = key
                break

        if attention_key is None:
            return

        attention = attention_maps[attention_key].squeeze(0).cpu().detach().numpy()

        # 어텐션 가중치를 적용한 특징맵 생성
        weighted_features = features * attention.reshape(-1, 1, 1)

        # 채널별 평균을 구해서 하나의 맵으로 만들기
        attention_map = np.mean(weighted_features, axis=0)

        # 원본 이미지 크기로 리사이즈
        attention_map = cv2.resize(attention_map, (original_image.shape[1], original_image.shape[0]))

        # 정규화
        attention_map = (attention_map - attention_map.min()) / (attention_map.max() - attention_map.min())

        # 히트맵 생성
        heatmap = cv2.applyColorMap(np.uint8(255 * attention_map), cv2.COLORMAP_JET)

        # 원본 이미지와 블렌딩
        overlay = cv2.addWeighted(original_image, 0.6, heatmap, 0.4, 0)

        # 시각화
        plt.figure(figsize=(15, 5))

        plt.subplot(1, 3, 1)
        plt.imshow(original_image)
        plt.title('Original Image')
        plt.axis('off')

        plt.subplot(1, 3, 2)
        plt.imshow(attention_map, cmap='hot')
        plt.title(f'Attention Map - {layer_name}')
        plt.axis('off')

        plt.subplot(1, 3, 3)
        plt.imshow(overlay)
        plt.title(f'Attention Overlay - {layer_name}')
        plt.axis('off')

        plt.tight_layout()
        plt.show()

    def visualize_all_layers(self, image_path):
        """모든 층을 시각화"""
        input_tensor, original_image = self.preprocess_image(image_path)

        # 모델 실행
        with torch.no_grad():
            _ = self.model(input_tensor)

        # 특징맵 시각화
        print("=== Feature Maps Visualization ===")
        for layer_name in self.model.feature_maps.keys():
            print(f"Visualizing {layer_name}...")
            self.visualize_feature_maps(self.model.feature_maps, layer_name)

        # 어텐션 맵 시각화
        print("\n=== Attention Maps Visualization ===")
        for attention_name in self.model.attention_maps.keys():
            print(f"Visualizing {attention_name}...")
            self.visualize_attention_maps(self.model.attention_maps, attention_name)

        # 어텐션 오버레이 시각화
        print("\n=== Attention Overlay Visualization ===")
        for layer_name in ['layer1', 'layer2', 'layer3', 'layer4']:
            print(f"Creating overlay for {layer_name}...")
            self.create_attention_overlay(original_image, self.model.feature_maps,
                                          self.model.attention_maps, layer_name)


# 사용 예시
if __name__ == "__main__":
    # 모델 생성
    model = SEResNet(num_classes=1000)

    # 시각화 도구 생성
    visualizer = SENetVisualizer(model)

    # 이미지 경로 (세미나에서는 골든 리트리버 사진을 사용)
    image_path = sys.argv[1] if len(sys.argv) > 1 else "dog.jpg"

    # 모든 층 시각화 실행
    visualizer.visualize_all_layers(image_path)

    # 특정 층만 시각화하고 싶은 경우
    # input_tensor, original_image = visualizer.preprocess_image(image_path)
    # with torch.no_grad():
    #     _ = model(input_tensor)
    #
    # # 특정 층의 특징맵 시각화
    # visualizer.visualize_feature_maps(model.feature_maps, 'layer2')
    #
    # # 특정 SE 블록의 어텐션 맵 시각화
    # visualizer.visualize_attention_maps(model.attention_maps, 'layer2_block_0_se')
