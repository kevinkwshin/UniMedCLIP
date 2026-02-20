# UniMedCLIP

Unified Medical CLIP — 의료 신호/이미지와 텍스트의 멀티모달 학습 프레임워크 (1D·2D·3D 통합, MAE 사전학습 지원)

## 개요

- **CLIP 대조 학습**: Signal-Text 간 contrastive learning
- **MAE 사전학습**: Masked Autoencoder로 인코더 사전학습
- **다중 차원 지원**: 1D (ECG), 2D (X-ray), 3D (CT/MRI) 통일 지원
- **EMR 융합**: 초진기록(EMR) 활용한 멀티모달 융합 학습

---

## 저장소에 포함되지 않는 폴더 (로컬에서만 사용)

이 레포에는 **업로드하지 않는** 폴더가 있습니다. 클론 후 로컬에서 아래처럼 준비하면 됩니다.

| 폴더 | 설명 |
|------|------|
| **`logs/`** | 학습 시 자동 생성됩니다. 체크포인트(`*.pt`), 학습 로그, 메트릭 CSV, t-SNE 시각화 등이 `logs/{config_name}/` 아래에 저장됩니다. 용량이 크고 실험마다 달라지므로 Git에 넣지 않습니다. |
| **`huggingface_models/`** (또는 `hugginface_models/`) | 텍스트 인코더(BioMedBERT, MedCPT, BGE-M3 등)를 Hugging Face에서 받아 로컬에 캐시하는 폴더입니다. `hugging.py` 실행 시 생성되며, 모델 용량이 커서 저장소에는 포함하지 않습니다. 사용할 텍스트 인코더에 맞춰 `python hugging.py`로 필요한 모델만 받으면 됩니다. |

---

## 주요 파일

### models.py

모델 아키텍처 및 유틸리티 함수

| 클래스/함수 | 역할 |
|----------|------|
| `HieraEncoder` | 계층적 Vision Transformer (다중 스케일 특성 추출) |
| `HieraAutoEnc` | MAE 사전학습용 AutoEncoder |
| `PatchMasking` | MAE 스타일 패치 마스킹 |
| `build_signal_encoder()` | 인코더 빌더 (`vit` 또는 `hiera` 선택) |
| `build_mae_masking()` | 데이터 모드에 맞는 마스킹 생성 |
| `load_mae_pretrained_weights()` | MAE 가중치를 CLIP 모델에 로딩 |

### train_clip.py

CLIP 대조 학습 메인 스크립트

| 클래스/함수 | 역할 |
|----------|------|
| `Config` | YAML 기반 설정 관리 |
| `MedicalDataset` | 다중 형식 지원 데이터셋 (nii, npy, png 등) |
| `CLIPModel` | Signal-Text 대조 학습 모델 |
| `GatedFusion` | 학습 가능한 gate 기반 EMR 융합 |
| `CrossAttentionFusion` | Cross-attention 기반 EMR 융합 |
| `FiLMFusion` | FiLM (Feature-wise Linear Modulation) 융합 |
| `ClipLoss` / `SigLipLoss` | 대조 손실 함수 |

### train_mae.py

MAE 사전학습 스크립트

| 클래스/함수 | 역할 |
|----------|------|
| `MAEDataset` | 마스킹 적용 데이터셋 래퍼 |
| `visualize_reconstruction()` | 재구성 결과 시각화 |
| 학습 루프 | L1 + Contrastive + Frequency 손실 조합 |

---

## 지원 데이터 모드

| 모드 | 입력 형태 | 사용 예 | 패치 크기 예 |
|------|---------|--------|------------|
| `1d` | (B, C, L) | ECG, 시계열 신호 | 25, 50 |
| `2d` | (B, C, H, W) | X-ray, CT 슬라이스 | 16, (8, 16) |
| `3d` | (B, C, D, H, W) | CT, MRI 볼륨 | (4, 16, 16) |

---

## 인코더 타입

| 타입 | 설명 | 특징 |
|------|------|------|
| `vit` | MONAI ViT | 균일 해상도, 빠른 학습 |
| `hiera` | Hierarchical ViT | 다중 스케일 특성, 큰 입력에 효율적 |

---

## 설정 파일 (YAML)

```yaml
# === 데이터 설정 ===
data_mode: '2d'                    # '1d', '2d', '3d'
excel_file: './data/metadata.xlsx'
data_root: './data/images'
text_column: 'report'
signal_path_column: 'path'
input_size: [224, 224]             # 1d: [5000], 2d: [H, W], 3d: [D, H, W]
input_channels: 3
norm_mode: 'minmax'                # 'zscore', 'minmax', 'minmax_clip', 'hu'

# === 인코더 설정 ===
encoder_type: 'hiera'              # 'vit' 또는 'hiera'
monai_patch_size: 16
monai_embed_dim: 768
monai_num_heads: 12
monai_num_layers: 12

# === 텍스트 인코더 ===
text_encoder_type: 'medcpt'        # 'biomedbert', 'pubmedbert', 'medcpt', 'bge-m3'
embed_dim: 512

# === 학습 설정 ===
epochs: 50
batch_size: 32
lr_signal_encoder: 1e-4
lr_text_encoder: 1e-5
freeze_text_encoder: true
loss_type: 'clip'                  # 'clip' 또는 'siglip'

# === MAE 사전학습 ===
mae_epochs: 100
mae_batch_size: 64
mae_lr: 1e-4
mae_mask_ratio: 0.4

# === EMR 융합 (선택) ===
use_emr_fusion: false
emr_column: 'emr_text'
fusion_type: 'gated'               # 'gated', 'cross_attention', 'film'

# === SWA (선택) ===
use_swa: true
swa_lr: 0.0001
swa_start_ratio: 0.75
```

---

## 사용법

### 1. MAE 사전학습

```bash
python train_mae.py config/your_config.yaml
```

텍스트 없이 이미지만으로 인코더 사전학습 (self-supervised)

### 2. CLIP 학습

```bash
python train_clip.py config/your_config.yaml
```

MAE 가중치 자동 로딩 (`use_pretrained_signal_encoder: true`)

### 3. 디버그 모드

```bash
python train_mae.py config/your_config.yaml --debug
python train_clip.py config/your_config.yaml --debug
```

소량 데이터로 빠른 테스트

---

## 출력 파일

```
logs/{config_name}/
├── mae_encoder.pt           # MAE 인코더 가중치 (CLIP용)
├── mae_best.pt              # MAE 전체 모델
├── mae_reconstruction_*.png # MAE 재구성 시각화
├── best_model.pt            # CLIP 최고 성능 모델
├── checkpoint_epoch_*.pt    # 주기적 체크포인트
├── training_log.txt         # 학습 로그
├── training_metrics.csv     # 메트릭 CSV
└── tsne_epoch_*.png         # t-SNE 시각화
```

---

## 데이터 요구사항

### Excel 파일 형식

| 컬럼명 | 설명 | 필수 |
|--------|------|------|
| `path` (또는 `signal_path_column`) | 이미지/신호 파일 경로 | O |
| `report` (또는 `text_column`) | 텍스트 레이블 | CLIP: O, MAE: X |
| `split` | 'train', 'val', 'test' | O |
| `emr` (선택) | 초진기록 텍스트 | EMR 융합 시 |

### 지원 파일 형식

- **3D**: `.nii`, `.nii.gz`, `.npy`
- **2D**: `.png`, `.jpg`, `.tiff`, `.npy`
- **1D**: `.npy`, `.csv`

---

## 핵심 기능

| 기능 | 설명 |
|------|------|
| **MAE 사전학습** | 텍스트 없이 이미지만으로 인코더 학습 |
| **CLIP 대조학습** | Signal-Text 멀티모달 표현 학습 |
| **EMR 융합** | 초진기록을 Signal에 융합하여 학습 |
| **다중 차원** | 1D/2D/3D 통일된 인터페이스 |
| **SWA** | Stochastic Weight Averaging으로 일반화 향상 |
| **다중 인코더** | ViT, Hiera 선택 가능 |
| **다중 텍스트 인코더** | BioMedBERT, MedCPT, BGE-M3 등 |
