# image_classification_label_quality

A model that classifies whether the sticker label on a bottle is normal or faulty (lifted or torn).
It attaches three classification heads to a ConvNeXt-Base backbone (timm `convnext_base`, `tu-convnext_base` in smp notation) and ensembles them.

## Model architecture

```mermaid
flowchart TD
    IN["Input image<br/>3 × 224 × 224"]
    STEM["stem · frozen<br/>4×4 conv<br/>stride 4<br/>128 × 56 × 56"]
    S0["stage 0 · frozen<br/>3 blocks<br/>128 × 56 × 56"]
    S1["stage 1 · frozen<br/>3 blocks<br/>256 × 28 × 28"]
    S2["stage 2 · fine-tuned<br/>27 blocks<br/>512 × 14 × 14"]
    S3["stage 3 · fine-tuned<br/>3 blocks<br/>1024 × 7 × 7"]
    IN --> STEM --> S0 --> S1 --> S2 --> S3

    S3 --> P1["Average pooling<br/>1024"]
    S3 --> P2["Max pooling<br/>1024"]
    S2 --> P3["Average + max<br/>pooling<br/>512 + 512"]

    P1 --> H1["H1 · s3_avg<br/>LayerNorm<br/>Dropout<br/>Linear → 2"]
    P2 --> H2["H2 · s3_max<br/>LayerNorm<br/>Dropout<br/>Linear → 2"]
    P3 --> H3["H3 · s2_avgmax<br/>LayerNorm<br/>Dropout<br/>Linear → 2"]

    H1 -- softmax --> ENS
    H2 -- softmax --> ENS
    H3 -- softmax --> ENS
    ENS["Average probabilities"] --> OUT["Prediction<br/>normal / faulty"]

    classDef frozen fill:#e3ecf8,stroke:#5b84c4,color:#1a1a1a
    classDef tuned fill:#fde6d5,stroke:#e0823d,color:#1a1a1a
    classDef head fill:#dff3ea,stroke:#3a9d7a,color:#1a1a1a
    class STEM,S0,S1 frozen
    class S2,S3 tuned
    class H1,H2,H3 head
```

| Color | Section | Parameters | Trained? |
|---|---|---|---|
| Blue | stem, stages 0–1 | 2.2M | Always frozen |
| Orange | stages 2–3 | 85.4M | Fine-tuned in phase 2 |
| Green | 3 classification heads | 4,098 each | Trained from scratch |

The last line in each box is the output size (channels × height × width). The model has 87.6M parameters in total.

### ConvNeXt block

Every stage repeats the block below. Downsampling is a LayerNorm followed by a 2×2 conv (stride 2), which halves the resolution and doubles the number of channels.

```mermaid
flowchart LR
    X["Input<br/>C × H × W"] --> DW["7×7<br/>depthwise conv"]
    DW --> LN["LayerNorm"]
    LN --> FC1["Linear<br/>C → 4C"]
    FC1 --> ACT["GELU"]
    ACT --> FC2["Linear<br/>4C → C"]
    FC2 --> LS["layer scale"]
    LS --> ADD(("+"))
    X -- residual connection --> ADD
    ADD --> Y["Output<br/>C × H × W"]
```

### Classification heads

The three heads share the same structure (LayerNorm → Dropout 0.2 → Linear, 4,098 parameters each). Because each receives a different feature as input, each bases its decision on different evidence.

| Head | Input | What it looks at |
|---|---|---|
| H1 `s3_avg` | stage 3 average pooling (7×7) | Global context of the whole image |
| H2 `s3_max` | stage 3 max pooling (7×7) | The single most strongly activated spot. Catches a label that is lifted in just one place |
| H3 `s2_avgmax` | stage 2 average + max pooling (14×14) | Local shapes at a finer resolution |

H1's LayerNorm inherits the final LayerNorm of the pretrained ConvNeXt as is, and every Linear layer is zero-initialized.

### Ensemble

The per-head softmax probabilities are averaged, not the logits. Averaging logits lets a single overconfident head dominate the result, whereas averaging probabilities caps each head's influence at 1/3.

$$p(c \mid x) = \frac{1}{3}\sum_{k=1}^{3} \mathrm{softmax}(z_k)_c$$

At inference time, the three probabilities from a horizontally flipped copy of the input are added as well, so six probabilities are averaged in total.

## Training

```mermaid
flowchart LR
    A["Phase 1<br/>epochs 1–10<br/>heads only"] --> B["Phase 2<br/>epochs 11–30<br/>stages 2–3<br/>+ heads"]
    B --> C["Validate every epoch<br/>update best_model.pt<br/>at the lowest<br/>eval_loss"]
```

| | Phase 1 (heads only) | Phase 2 (fine-tuning) |
|---|---|---|
| Learning rate | heads 1e-3 | stage 2 5e-6, stage 3 2e-5, heads 1e-4 |
| Schedule | 0.5-epoch warmup + cosine | 2-epoch warmup + cosine |
| Weight decay | 0.01 | 0.05 |
| Peak VRAM (RTX 5080) | ~0.6 GB | ~2.8 GB |

- **Loss**: the mean of the per-head cross-entropy losses (label smoothing 0.1). No loss is applied to the ensemble output, so the heads learn independently of one another.
- **Mixed precision**: uses `torch.amp.autocast` (fp16) and `torch.amp.GradScaler`. Pooling, the heads, and the loss are computed in float32.
- **Augmentation**: horizontal flip, ±10° rotation, slight translation and scaling, and mild color jitter. Aggressive crops, blur, RandomErasing, and mixup are not used because they can erase the thin defect traces along the label edge.
- **Epoch**: the 64 training images are repeated 4 times with different augmentations, which gives 16 steps at batch size 16.

## Usage

```bash
pip install torch torchvision timm opencv-python matplotlib safetensors

python train_test.py train    # train
python train_test.py test     # evaluate (test split by default; --split valid is also available)
```

- **Pretrained weights**: if `weights/model.safetensors` is missing, it is downloaded automatically from Hugging Face [`timm/convnext_base.fb_in22k_ft_in1k`](https://huggingface.co/timm/convnext_base.fb_in22k_ft_in1k) when training starts (354 MB).
- **Training outputs**: `weights/best_model.pt`, `results/train_log.csv`, and `results/loss_curve.png` (updated every epoch).
- **Evaluation outputs**: `results/<split>/` receives each image with its predicted class written at the top, plus `summary.jpg` and `metrics.json`.

## Results

| Split | Accuracy | Loss |
|---|---|---|
| valid (9 images) | 8/9 | 0.198 |
| test (19 images) | 18/19 | 0.222 |

Loss is the mean of the per-class means. Both misclassified images are faulty labels predicted as normal. With this few images a single test image is worth 5.3 percentage points, so treat these numbers as indicative only.

![Loss curve](results/loss_curve.png)

![Predictions on the test split](results/test/summary.jpg)

## Dataset

Version 2 of [sticker label 2](https://universe.roboflow.com/pzys-workspace/sticker-label-2) (Roboflow Universe, pzys-workspace, CC BY 4.0) is included under `data/`. It contains 92 images at 224×224: 64 train, 9 valid, and 19 test.
