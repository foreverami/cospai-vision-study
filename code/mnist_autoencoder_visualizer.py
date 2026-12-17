"""MNIST 오토인코더 과정 시각화 (Keras).

2025 여름 CosPAi 세미나(7.31 오토인코더 회차)에서 쓴 학습용 코드.
784-500-100-2 Dense 인코더와 대칭 디코더를 학습한 뒤 아래를 그린다.
  1) 에폭별 loss·MAE   2) 층별 활성화   3) 원본·복원·오차
  4) 2D 잠재 공간 분포   5) 잠재 공간 격자에서 생성한 이미지
figures/ 의 ae_*.png 가 이 코드로 만든 그림이다.

실행: python mnist_autoencoder_visualizer.py
"""
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import warnings
warnings.filterwarnings('ignore')


class MNISTAutoencoderVisualizer:
    def __init__(self, encoding_dim=2):
        self.encoding_dim = encoding_dim
        self.autoencoder = None
        self.encoder = None
        self.decoder = None
        self.history = None

    def load_data(self):
        """MNIST 데이터 로드 및 전처리"""
        (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

        # 정규화 (0-1 범위)
        x_train = x_train.astype('float32') / 255.0
        x_test = x_test.astype('float32') / 255.0

        # 평탄화 (28x28 -> 784)
        x_train = x_train.reshape((len(x_train), np.prod(x_train.shape[1:])))
        x_test = x_test.reshape((len(x_test), np.prod(x_test.shape[1:])))

        print(f"훈련 데이터 형태: {x_train.shape}")
        print(f"테스트 데이터 형태: {x_test.shape}")

        return (x_train, y_train), (x_test, y_test)

    def build_autoencoder(self):
        """오토인코더 모델 구축"""
        # 입력층
        input_img = keras.Input(shape=(784,))

        # 인코더
        encoded = layers.Dense(500, activation='relu', name='encoder_layer1')(input_img)
        encoded = layers.Dense(100, activation='relu', name='encoder_layer2')(encoded)
        encoded = layers.Dense(self.encoding_dim, activation='linear', name='latent_space')(encoded)

        # 디코더
        decoded = layers.Dense(100, activation='relu', name='decoder_layer1')(encoded)
        decoded = layers.Dense(500, activation='relu', name='decoder_layer2')(decoded)
        decoded = layers.Dense(784, activation='sigmoid', name='output_layer')(decoded)

        # 전체 오토인코더
        self.autoencoder = keras.Model(input_img, decoded, name='autoencoder')

        # 인코더만 분리
        self.encoder = keras.Model(input_img, encoded, name='encoder')

        # 디코더만 분리
        encoded_input = keras.Input(shape=(self.encoding_dim,))
        decoder_layers = self.autoencoder.layers[-3](encoded_input)
        decoder_layers = self.autoencoder.layers[-2](decoder_layers)
        decoder_layers = self.autoencoder.layers[-1](decoder_layers)
        self.decoder = keras.Model(encoded_input, decoder_layers, name='decoder')

        print("오토인코더 구조:")
        self.autoencoder.summary()

        return self.autoencoder

    def train_autoencoder(self, x_train, x_test, epochs=50, batch_size=256):
        """오토인코더 훈련"""
        self.autoencoder.compile(optimizer='adam', loss='mse', metrics=['mae'])

        # 조기 종료 콜백
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=10, restore_best_weights=True
        )

        print("훈련 시작...")
        self.history = self.autoencoder.fit(
            x_train, x_train,
            epochs=epochs,
            batch_size=batch_size,
            shuffle=True,
            validation_data=(x_test, x_test),
            callbacks=[early_stopping],
            verbose=1
        )

        return self.history

    def visualize_training_history(self):
        """훈련 과정 시각화"""
        if self.history is None:
            print("훈련 기록이 없습니다. 먼저 모델을 훈련하세요.")
            return

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

        # 손실 함수
        ax1.plot(self.history.history['loss'], label='훈련 손실', linewidth=2)
        ax1.plot(self.history.history['val_loss'], label='검증 손실', linewidth=2)
        ax1.set_title('모델 손실', fontsize=14, fontweight='bold')
        ax1.set_xlabel('에포크')
        ax1.set_ylabel('손실')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # MAE
        ax2.plot(self.history.history['mae'], label='훈련 MAE', linewidth=2)
        ax2.plot(self.history.history['val_mae'], label='검증 MAE', linewidth=2)
        ax2.set_title('평균 절대 오차', fontsize=14, fontweight='bold')
        ax2.set_xlabel('에포크')
        ax2.set_ylabel('MAE')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    def visualize_layer_activations(self, x_sample, sample_idx=0):
        """각 레이어의 활성화 시각화"""
        if self.autoencoder is None:
            print("모델이 없습니다. 먼저 모델을 구축하고 훈련하세요.")
            return

        # 각 레이어의 출력을 얻기 위한 모델들 생성
        layer_outputs = []
        layer_names = []

        for i, layer in enumerate(self.autoencoder.layers[1:]):  # 입력층 제외
            if hasattr(layer, 'activation'):
                temp_model = keras.Model(inputs=self.autoencoder.input,
                                         outputs=layer.output)
                output = temp_model.predict(x_sample[sample_idx:sample_idx+1], verbose=0)
                layer_outputs.append(output[0])
                layer_names.append(f"{layer.name}\n({output.shape[1]} units)")

        # 시각화
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        axes = axes.flatten()

        # 원본 이미지
        axes[0].imshow(x_sample[sample_idx].reshape(28, 28), cmap='gray')
        axes[0].set_title('원본 이미지\n(28×28 = 784)', fontweight='bold')
        axes[0].axis('off')

        # 각 레이어 활성화
        for i, (output, name) in enumerate(zip(layer_outputs, layer_names)):
            if i >= 7:  # 최대 7개 레이어만 표시
                break

            ax = axes[i+1]

            if len(output) == 2:  # 잠재 공간
                # 2D 잠재 공간을 점으로 표시
                ax.scatter(output[0], output[1], s=100, c='red', alpha=0.7)
                ax.set_xlim(-3, 3)
                ax.set_ylim(-3, 3)
                ax.grid(True, alpha=0.3)
                ax.set_title(name, fontweight='bold')
                ax.text(0.02, 0.98, f'z1={output[0]:.2f}\nz2={output[1]:.2f}',
                        transform=ax.transAxes, verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
            else:
                # 다른 레이어는 히트맵으로 표시
                n_units = len(output)
                grid_size = int(np.ceil(np.sqrt(n_units)))

                # 활성화를 2D 그리드로 재구성
                padded_output = np.zeros(grid_size * grid_size)
                padded_output[:n_units] = output
                activation_grid = padded_output.reshape(grid_size, grid_size)

                im = ax.imshow(activation_grid, cmap='viridis', aspect='auto')
                ax.set_title(name, fontweight='bold')
                ax.axis('off')

                # 컬러바 추가
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        plt.tight_layout()
        plt.show()

    def visualize_reconstruction(self, x_test, y_test, n_samples=10):
        """원본과 복원된 이미지 비교"""
        if self.autoencoder is None:
            print("모델이 없습니다. 먼저 모델을 구축하고 훈련하세요.")
            return

        # 예측
        decoded_imgs = self.autoencoder.predict(x_test[:n_samples], verbose=0)

        fig, axes = plt.subplots(3, n_samples, figsize=(20, 6))

        for i in range(n_samples):
            # 원본 이미지
            axes[0, i].imshow(x_test[i].reshape(28, 28), cmap='gray')
            axes[0, i].set_title(f'원본 (숫자: {y_test[i]})')
            axes[0, i].axis('off')

            # 복원된 이미지
            axes[1, i].imshow(decoded_imgs[i].reshape(28, 28), cmap='gray')
            axes[1, i].set_title('복원된 이미지')
            axes[1, i].axis('off')

            # 차이 (오차)
            diff = np.abs(x_test[i] - decoded_imgs[i])
            axes[2, i].imshow(diff.reshape(28, 28), cmap='hot')
            axes[2, i].set_title(f'차이 (MSE: {np.mean(diff**2):.4f})')
            axes[2, i].axis('off')

        plt.tight_layout()
        plt.show()

    def visualize_latent_space(self, x_test, y_test, n_samples=5000):
        """2D 잠재 공간 시각화"""
        if self.encoder is None or self.encoding_dim != 2:
            print("2D 잠재 공간 시각화를 위해서는 encoding_dim=2로 설정해야 합니다.")
            return

        # 잠재 공간으로 인코딩
        encoded_imgs = self.encoder.predict(x_test[:n_samples], verbose=0)

        plt.figure(figsize=(12, 10))
        scatter = plt.scatter(encoded_imgs[:, 0], encoded_imgs[:, 1],
                              c=y_test[:n_samples], cmap='tab10', alpha=0.7)
        plt.colorbar(scatter, label='숫자 클래스')
        plt.xlabel('잠재 차원 1', fontsize=12)
        plt.ylabel('잠재 차원 2', fontsize=12)
        plt.title('2D 잠재 공간에서의 MNIST 숫자 분포', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)

        # 각 숫자별 중심점 표시
        for digit in range(10):
            mask = y_test[:n_samples] == digit
            if np.any(mask):
                center = np.mean(encoded_imgs[mask], axis=0)
                plt.annotate(str(digit), center, fontsize=12, fontweight='bold',
                             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

        plt.show()

    def generate_from_latent_space(self, n_samples=15, range_limit=3):
        """잠재 공간에서 새로운 이미지 생성"""
        if self.decoder is None or self.encoding_dim != 2:
            print("2D 잠재 공간에서 생성하기 위해서는 encoding_dim=2로 설정해야 합니다.")
            return

        # 잠재 공간에서 균등하게 샘플링
        figure = np.zeros((28 * n_samples, 28 * n_samples))
        grid_x = np.linspace(-range_limit, range_limit, n_samples)
        grid_y = np.linspace(-range_limit, range_limit, n_samples)

        for i, yi in enumerate(grid_x):
            for j, xi in enumerate(grid_y):
                z_sample = np.array([[xi, yi]])
                x_decoded = self.decoder.predict(z_sample, verbose=0)
                digit = x_decoded[0].reshape(28, 28)
                figure[i * 28: (i + 1) * 28,
                       j * 28: (j + 1) * 28] = digit

        plt.figure(figsize=(15, 15))
        plt.imshow(figure, cmap='gray')
        plt.title(f'잠재 공간에서 생성된 이미지들\n(범위: {-range_limit} ~ {range_limit})',
                  fontsize=16, fontweight='bold')
        plt.axis('off')
        plt.show()

    def save_model(self, filepath):
        """모델 저장"""
        if self.autoencoder is not None:
            self.autoencoder.save(filepath)
            print(f"모델이 {filepath}에 저장되었습니다.")

    def load_model(self, filepath):
        """모델 로드"""
        self.autoencoder = keras.models.load_model(filepath)

        # 인코더와 디코더 재구성
        input_img = self.autoencoder.input
        encoded = self.autoencoder.get_layer('latent_space').output
        self.encoder = keras.Model(input_img, encoded, name='encoder')

        encoded_input = keras.Input(shape=(self.encoding_dim,))
        decoder_layers = self.autoencoder.layers[-3](encoded_input)
        decoder_layers = self.autoencoder.layers[-2](decoder_layers)
        decoder_layers = self.autoencoder.layers[-1](decoder_layers)
        self.decoder = keras.Model(encoded_input, decoder_layers, name='decoder')

        print(f"모델이 {filepath}에서 로드되었습니다.")


def main():
    """메인 실행 함수"""
    print("🧠 MNIST 오토인코더 시각화 시작!")
    print("=" * 50)

    # 시각화 객체 생성
    visualizer = MNISTAutoencoderVisualizer(encoding_dim=2)

    # 1. 데이터 로드
    print("\n📊 1. 데이터 로드 중...")
    (x_train, y_train), (x_test, y_test) = visualizer.load_data()

    # 2. 모델 구축
    print("\n🏗️ 2. 오토인코더 모델 구축 중...")
    autoencoder = visualizer.build_autoencoder()

    # 3. 모델 훈련
    print("\n🚀 3. 모델 훈련 중...")
    history = visualizer.train_autoencoder(x_train, x_test, epochs=30)

    # 4. 시각화들
    print("\n📈 4. 훈련 과정 시각화")
    visualizer.visualize_training_history()

    print("\n🔍 5. 레이어별 활성화 시각화")
    visualizer.visualize_layer_activations(x_test, sample_idx=0)

    print("\n🖼️ 6. 원본 vs 복원 이미지 비교")
    visualizer.visualize_reconstruction(x_test, y_test, n_samples=10)

    print("\n🗺️ 7. 2D 잠재 공간 시각화")
    visualizer.visualize_latent_space(x_test, y_test)

    print("\n✨ 8. 잠재 공간에서 새로운 이미지 생성")
    visualizer.generate_from_latent_space()

    # 9. 모델 저장
    print("\n💾 9. 모델 저장")
    visualizer.save_model('mnist_autoencoder.h5')

    print("\n🎉 시각화 완료!")


if __name__ == "__main__":
    # 필요한 라이브러리 설치 안내
    print("필요한 라이브러리:")
    print("pip install tensorflow matplotlib numpy")
    print("-" * 50)

    main()
