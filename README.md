# image_classification_label_quality

병에 붙은 스티커 라벨이 정상인지 불량(들뜸·찢김)인지 분류하는 모델입니다.
ConvNeXt-Base 백본(timm `convnext_base`, smp 표기로는 `tu-convnext_base`)에 분류 헤드 3개를 달아 앙상블합니다.

## 모델 구조

```mermaid
flowchart TD
    IN["입력 이미지<br/>3 × 224 × 224"]
    STEM["stem · 고정<br/>4×4 conv<br/>stride 4<br/>128 × 56 × 56"]
    S0["stage 0 · 고정<br/>블록 × 3<br/>128 × 56 × 56"]
    S1["stage 1 · 고정<br/>블록 × 3<br/>256 × 28 × 28"]
    S2["stage 2 · 학습<br/>블록 × 27<br/>512 × 14 × 14"]
    S3["stage 3 · 학습<br/>블록 × 3<br/>1024 × 7 × 7"]
    IN --> STEM --> S0 --> S1 --> S2 --> S3

    S3 --> P1["평균 풀링<br/>1024"]
    S3 --> P2["최대 풀링<br/>1024"]
    S2 --> P3["평균 + 최대<br/>풀링<br/>512 + 512"]

    P1 --> H1["H1 · s3_avg<br/>LayerNorm<br/>Dropout<br/>Linear → 2"]
    P2 --> H2["H2 · s3_max<br/>LayerNorm<br/>Dropout<br/>Linear → 2"]
    P3 --> H3["H3 · s2_avgmax<br/>LayerNorm<br/>Dropout<br/>Linear → 2"]

    H1 -- softmax --> ENS
    H2 -- softmax --> ENS
    H3 -- softmax --> ENS
    ENS["확률 평균"] --> OUT["예측<br/>정상 / 불량"]

    classDef frozen fill:#e3ecf8,stroke:#5b84c4,color:#1a1a1a
    classDef tuned fill:#fde6d5,stroke:#e0823d,color:#1a1a1a
    classDef head fill:#dff3ea,stroke:#3a9d7a,color:#1a1a1a
    class STEM,S0,S1 frozen
    class S2,S3 tuned
    class H1,H2,H3 head
```

| 색 | 구간 | 파라미터 | 학습 여부 |
|---|---|---|---|
| 파랑 | stem, stage 0·1 | 2.2M | 항상 고정 |
| 주황 | stage 2·3 | 85.4M | 2단계에서 미세조정 |
| 초록 | 분류 헤드 3개 | 각 4,098 | 처음부터 학습 |

각 칸의 마지막 줄은 출력 크기(채널 × 높이 × 너비)입니다. 전체 파라미터는 87.6M입니다.

### ConvNeXt 블록

모든 stage는 아래 블록을 반복합니다. 다운샘플은 LayerNorm 뒤에 2×2 conv(stride 2)를 둔 것으로, 해상도를 절반으로 줄이고 채널을 두 배로 늘립니다.

```mermaid
flowchart LR
    X["입력<br/>C × H × W"] --> DW["7×7<br/>depthwise conv"]
    DW --> LN["LayerNorm"]
    LN --> FC1["Linear<br/>C → 4C"]
    FC1 --> ACT["GELU"]
    ACT --> FC2["Linear<br/>4C → C"]
    FC2 --> LS["layer scale"]
    LS --> ADD(("+"))
    X -- 잔차 연결 --> ADD
    ADD --> Y["출력<br/>C × H × W"]
```

### 분류 헤드

헤드 3개는 구조가 같습니다(LayerNorm → Dropout 0.2 → Linear, 각 4,098개 파라미터). 서로 다른 특징을 입력으로 받기 때문에 서로 다른 근거로 판단합니다.

| 헤드 | 입력 | 보는 것 |
|---|---|---|
| H1 `s3_avg` | stage 3 평균 풀링 (7×7) | 이미지 전체의 문맥 |
| H2 `s3_max` | stage 3 최대 풀링 (7×7) | 가장 강하게 반응한 한 곳. 라벨이 한 군데만 들떠도 잡아냄 |
| H3 `s2_avgmax` | stage 2 평균 + 최대 풀링 (14×14) | 더 촘촘한 해상도의 국소 형상 |

H1의 LayerNorm은 사전학습된 ConvNeXt의 마지막 LayerNorm을 그대로 이어받고, 모든 Linear는 0으로 초기화합니다.

### 앙상블

로짓이 아니라 헤드별 softmax 확률을 평균합니다. 로짓을 평균하면 과신하는 헤드 하나가 결과를 지배하지만, 확률을 평균하면 각 헤드의 영향이 1/3로 제한됩니다.

$$p(c \mid x) = \frac{1}{3}\sum_{k=1}^{3} \mathrm{softmax}(z_k)_c$$

추론할 때는 좌우 반전한 입력의 확률 3개를 더해 6개를 평균합니다.

## 학습

```mermaid
flowchart LR
    A["1단계<br/>epoch 1–10<br/>헤드만 학습"] --> B["2단계<br/>epoch 11–30<br/>stage 2·3<br/>+ 헤드 학습"]
    B --> C["매 epoch 검증<br/>eval_loss 최저<br/>best_model.pt<br/>갱신"]
```

| 항목 | 1단계 (헤드만) | 2단계 (미세조정) |
|---|---|---|
| 학습률 | 헤드 1e-3 | stage 2 5e-6, stage 3 2e-5, 헤드 1e-4 |
| 스케줄 | warmup 0.5 epoch + cosine | warmup 2 epoch + cosine |
| weight decay | 0.01 | 0.05 |
| 최대 VRAM (RTX 5080) | 약 0.6GB | 약 2.8GB |

- **손실**: 헤드별 교차 엔트로피의 평균입니다(label smoothing 0.1). 앙상블 출력에는 손실을 걸지 않아 헤드들이 서로 독립적으로 학습됩니다.
- **Mixed precision**: `torch.amp.autocast`(fp16)와 `torch.amp.GradScaler`를 씁니다. 풀링, 헤드, 손실은 float32로 계산합니다.
- **증강**: 좌우 반전, ±10° 회전, 소폭 이동·확대축소, 약한 색상 변화입니다. 라벨 가장자리의 얇은 불량 흔적을 지울 수 있는 강한 크롭, 블러, RandomErasing, mixup은 쓰지 않습니다.
- **epoch**: 학습 이미지 64장을 증강을 달리해 4번 반복하므로 배치 16 기준 16 step입니다.

## 실행

```bash
pip install torch torchvision timm opencv-python matplotlib safetensors

python train_test.py train    # 학습
python train_test.py test     # 검증 (기본 test 분할, --split valid 가능)
```

- **사전학습 가중치**: `weights/model.safetensors`가 없으면 학습을 시작할 때 Hugging Face의 [`timm/convnext_base.fb_in22k_ft_in1k`](https://huggingface.co/timm/convnext_base.fb_in22k_ft_in1k)에서 자동으로 내려받습니다(354MB).
- **학습 결과물**: `weights/best_model.pt`, `results/train_log.csv`, `results/loss_curve.png`(epoch마다 갱신)가 만들어집니다.
- **검증 결과물**: `results/<분할>/`에 예측 클래스를 상단에 적은 이미지, `summary.jpg`, `metrics.json`이 저장됩니다.

## 결과

| 분할 | 정확도 | 손실 |
|---|---|---|
| valid (9장) | 8/9 | 0.198 |
| test (19장) | 18/19 | 0.222 |

손실은 클래스별 평균의 평균입니다. 틀린 두 장은 모두 불량을 정상으로 본 경우입니다. 이미지 수가 적어 test 한 장이 5.3%p에 해당하므로 수치는 참고용으로만 보세요.

![손실 곡선](results/loss_curve.png)

![test 분할 예측](results/test/summary.jpg)

## 데이터셋

[sticker label 2](https://universe.roboflow.com/pzys-workspace/sticker-label-2) (Roboflow Universe, pzys-workspace, CC BY 4.0)의 v2를 `data/`에 포함했습니다. 224×224 이미지 92장이며 train 64장, valid 9장, test 19장입니다.
