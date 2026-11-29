"""스티커 라벨 불량 분류 (ConvNeXt-Base, timm `convnext_base` = smp의 `tu-convnext_base` 백본).

사용법:
    python train_test.py train      # 학습 (eval_loss 최저일 때 weights/best_model.pt 갱신,
                                    #       epoch마다 results/loss_curve.png 손실 곡선 갱신)
    python train_test.py test       # 검증 (test 분할 평가 + 예측 클래스를 이미지 상단에 표시해 저장)

설계 요약
- 백본: stem·stage0·stage1 고정, stage2·stage3 미세조정 (64장 규모에서 과적합과 VRAM을 줄임)
- 헤드 3개: 구조는 동일(LayerNorm -> Dropout -> Linear)하고 입력만 서로 다르게 준다
    H1 stage3 평균 풀링 (7x7, 전역 문맥)
    H2 stage3 최대 풀링 (국소 결함: 라벨이 한 곳만 들떠도 반응)
    H3 stage2 평균+최대 풀링 (더 촘촘한 14x14 해상도)
  검증 세트 기준 4개 조합을 시드 3개씩 비교해 eval_loss가 가장 낮았던 조합이다.
- 앙상블: 헤드별 softmax 확률의 평균 (로짓 평균과 달리 과신하는 헤드 하나가 결과를 지배하지 못함)
- 학습: 1단계 헤드만(선형 프로브) -> 2단계 백본 미세조정, torch.amp mixed precision
- 사전학습 가중치(weights/model.safetensors)가 없으면 학습 시작 시 Hugging Face에서 자동으로 내려받는다
"""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.figure import Figure      # pyplot을 쓰지 않으므로 창이 뜨지 않고 화면 없는 환경에서도 동작
from matplotlib.ticker import MaxNLocator
from safetensors.torch import load_file
from torchvision.transforms import v2 as T

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "sticker-label-2" / "v2-folder"
PRETRAINED = ROOT / "weights" / "model.safetensors"
BEST_PATH = ROOT / "weights" / "best_model.pt"
RESULT_DIR = ROOT / "results"

# 사전학습 가중치: timm `convnext_base.fb_in22k_ft_in1k` (ImageNet-22k 사전학습 후 1k 미세조정, 354MB)
PRETRAINED_URL = "https://huggingface.co/timm/convnext_base.fb_in22k_ft_in1k/resolve/main/model.safetensors"
PRETRAINED_SHA256 = "4853efc8d5dd3ed9b0f888a9c601d7556373599f944f9ac79af8b8ec81aa7381"

IMG_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
HEAD_NAMES = ("s3_avg", "s3_max", "s2_avgmax")
HEAD_DIMS = (1024, 1024, 1024)

# 화면에 표시할 이름 (cv2.putText는 한글을 그리지 못하므로 영문 표기)
DISPLAY_NAME = {"perfect sticker label": "NORMAL", "faulty sticker label": "FAULTY STICKER LABEL"}


# --------------------------------------------------------------------------- 데이터
def read_image(path):
    """한글 경로에서도 동작하도록 imdecode로 읽는다. BGR uint8 반환."""
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"cannot read image: {path}")
    return img


def write_image(path, img):
    ok, buf = cv2.imencode(Path(path).suffix, img)
    if not ok:
        raise RuntimeError(f"cannot encode image: {path}")
    buf.tofile(str(path))


class FolderDataset:
    """<split>/<class>/*.jpg 구조. 이미지가 적으므로 전부 메모리에 올려둔다."""

    def __init__(self, split_dir, classes=None):
        split_dir = Path(split_dir)
        if not split_dir.is_dir():
            sys.exit(f"[error] split folder not found: {split_dir}")
        self.classes = classes or sorted(d.name for d in split_dir.iterdir() if d.is_dir())
        self.paths, labels = [], []
        for ci, c in enumerate(self.classes):
            files = sorted(p for p in (split_dir / c).glob("*") if p.suffix.lower() in IMG_EXTS)
            self.paths += files
            labels += [ci] * len(files)
        if not self.paths:
            sys.exit(f"[error] no images under {split_dir}")
        self.labels = torch.tensor(labels)
        self.bgr = [read_image(p) for p in self.paths]
        self.rgb = [torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).contiguous()
                    for im in self.bgr]

    def __len__(self):
        return len(self.paths)

    def counts(self):
        return {c: int((self.labels == i).sum()) for i, c in enumerate(self.classes)}


def build_transform(train):
    to_float = [T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)]
    if not train:
        return T.Compose([T.Resize((IMG_SIZE, IMG_SIZE), antialias=True), *to_float])
    # 불량 신호(라벨 가장자리의 들뜸·찢김)는 프레임 가장자리에 있는 얇은 형상이라,
    # 그것을 지우거나 뭉갤 수 있는 증강(강한 크롭, RandomErasing, 블러, mixup/cutmix)은 쓰지 않는다.
    return T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE), antialias=True),
        T.RandomHorizontalFlip(0.5),
        T.Pad(32, padding_mode="reflect"),                      # 회전·축소 시 검은 모서리가 생기지 않게
        T.RandomAffine(degrees=10, translate=(0.03, 0.03), scale=(0.92, 1.08),
                       interpolation=T.InterpolationMode.BILINEAR),
        T.CenterCrop(IMG_SIZE),
        T.RandomApply([T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02)], p=0.8),
        *to_float,
    ])


def train_batches(ds, transform, batch_size, passes):
    """한 epoch = 증강을 달리한 `passes`회 반복. (이미지 64장이면 4회 = 16 step)"""
    idx = torch.cat([torch.randperm(len(ds)) for _ in range(passes)])
    for i in range(0, len(idx) - batch_size + 1, batch_size):
        b = idx[i:i + batch_size]
        yield torch.stack([transform(ds.rgb[j]) for j in b.tolist()]), ds.labels[b]


# --------------------------------------------------------------------------- 모델
def ensure_pretrained(path):
    """사전학습 가중치가 경로에 없으면 내려받는다. SHA-256이 맞을 때만 제자리에 둔다."""
    path = Path(path)
    if path.is_file():
        return path
    print(f"pretrained weights not found: {path}\ndownloading {PRETRAINED_URL}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")            # 받다가 끊긴 파일이 완성본으로 보이지 않게
    sha = hashlib.sha256()
    try:
        with urllib.request.urlopen(PRETRAINED_URL, timeout=60) as resp, open(tmp, "wb") as f:
            total = int(resp.headers.get("Content-Length") or 0)
            done, next_report = 0, 0.1
            while chunk := resp.read(1 << 20):
                f.write(chunk)
                sha.update(chunk)
                done += len(chunk)
                if total and done >= next_report * total:
                    print(f"  {done / 2**20:4.0f} / {total / 2**20:.0f} MiB", flush=True)
                    next_report += 0.1
    except OSError as e:
        tmp.unlink(missing_ok=True)
        sys.exit(f"[error] download failed: {e}\n        download the file yourself and save it as {path}")
    if sha.hexdigest() != PRETRAINED_SHA256:
        tmp.unlink(missing_ok=True)
        sys.exit("[error] downloaded file is incomplete or corrupted (SHA-256 mismatch). run again.")
    os.replace(tmp, path)
    print(f"saved: {path}")
    return path


class ClsHead(nn.Module):
    def __init__(self, in_dim, num_classes, drop):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim, eps=1e-6)
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(in_dim, num_classes)
        nn.init.zeros_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        return self.fc(self.drop(self.norm(x)))


class StickerClassifier(nn.Module):
    """ConvNeXt-Base + 서로 다른 특징을 보는 분류 헤드 3개. forward는 (헤드 수, B, 클래스 수) 로짓."""

    def __init__(self, num_classes, pretrained=None, drop_path=0.1, head_drop=0.2):
        super().__init__()
        bb = timm.create_model("convnext_base", pretrained=False, num_classes=0, drop_path_rate=drop_path)
        if pretrained is not None:
            sd = {k: v for k, v in load_file(str(pretrained)).items() if not k.startswith("head.fc.")}
            bb.load_state_dict(sd, strict=True)   # ImageNet 분류층 외에는 전부 일치해야 한다
        self.stem, self.stages = bb.stem, bb.stages
        self.heads = nn.ModuleList(ClsHead(d, num_classes, head_drop) for d in HEAD_DIMS)
        if pretrained is not None:               # H1은 사전학습된 최종 LayerNorm을 이어받는다
            self.heads[0].norm.load_state_dict(bb.head.norm.state_dict())
        for m in (self.stem, self.stages[0], self.stages[1]):
            m.requires_grad_(False)
        self.backbone_frozen = False
        self.freeze_backbone(True)

    def freeze_backbone(self, frozen):
        """stage2·stage3 학습 여부. (stem·stage0·stage1은 항상 고정)"""
        self.backbone_frozen = frozen
        for m in (self.stages[2], self.stages[3]):
            m.requires_grad_(not frozen)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        frozen = [self.stem, self.stages[0], self.stages[1]]
        if self.backbone_frozen:
            frozen += [self.stages[2], self.stages[3]]
        for m in frozen:                         # 고정 구간은 drop-path가 꺼지도록 항상 eval
            m.eval()
        return self

    def forward(self, x):
        with torch.no_grad():
            x = self.stages[1](self.stages[0](self.stem(x)))
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.backbone_frozen):
            s2 = self.stages[2](x)
            s3 = self.stages[3](s2)
        # 풀링·헤드·손실은 float32로 계산 (비용이 거의 없고 fp16 수치 문제를 피함)
        with torch.autocast(device_type=x.device.type, enabled=False):
            s2, s3 = s2.float(), s3.float()
            feats = (s3.mean((2, 3)),
                     s3.amax((2, 3)),
                     torch.cat([s2.mean((2, 3)), s2.amax((2, 3))], dim=1))
            return torch.stack([h(f) for h, f in zip(self.heads, feats)], dim=0)


def ensemble_log_probs(logits):
    """(M, B, C) 로짓 -> 헤드별 확률 평균의 로그 (B, C)."""
    return torch.logsumexp(F.log_softmax(logits.float(), dim=-1), dim=0) - math.log(logits.shape[0])


@torch.no_grad()
def predict(model, x, amp, tta=True):
    """원본 + 좌우반전의 3헤드 확률을 모두 평균. (앙상블 로그확률, 헤드별 로짓) 반환."""
    with torch.autocast(device_type=x.device.type, dtype=torch.float16, enabled=amp):
        logits = model(x)
        if tta:
            logits = torch.cat([logits, model(torch.flip(x, dims=[3]))], dim=0)
    return ensemble_log_probs(logits), logits[:len(HEAD_NAMES)]


@torch.no_grad()
def evaluate(model, ds, device, amp, batch_size=32):
    model.eval()
    tf = build_transform(train=False)
    logps, head_logits = [], []
    for i in range(0, len(ds), batch_size):
        x = torch.stack([tf(im) for im in ds.rgb[i:i + batch_size]]).to(device, memory_format=torch.channels_last)
        lp, hl = predict(model, x, amp)
        logps.append(lp.cpu())
        head_logits.append(hl.float().cpu())
    logp, y = torch.cat(logps), ds.labels
    nll = F.nll_loss(logp, y, reduction="none")
    per_class = torch.stack([nll[y == c].mean() for c in range(len(ds.classes)) if (y == c).any()])
    head_logits = torch.cat(head_logits, dim=1)
    return {
        "loss_balanced": per_class.mean().item(),      # 클래스별 평균의 평균 (분할의 클래스 비율에 흔들리지 않음)
        "loss_plain": nll.mean().item(),
        "acc": (logp.argmax(1) == y).float().mean().item(),
        "head_acc": [(h.argmax(1) == y).float().mean().item() for h in head_logits],
        "probs": logp.exp(),
        "labels": y,
    }


# --------------------------------------------------------------------------- 학습
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_optimizer(groups, weight_decay):
    """groups: [(모듈, lr)]. bias·정규화·layer-scale(1차원 파라미터)에는 weight decay를 주지 않는다."""
    params = []
    for module, lr in groups:
        decay = [p for p in module.parameters() if p.requires_grad and p.ndim > 1]
        no_decay = [p for p in module.parameters() if p.requires_grad and p.ndim <= 1]
        params += [{"params": decay, "lr": lr, "weight_decay": weight_decay},
                   {"params": no_decay, "lr": lr, "weight_decay": 0.0}]
    return torch.optim.AdamW([g for g in params if g["params"]])


def warmup_cosine(optimizer, total_steps, warmup_steps):
    def fn(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * t))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)


# (로그 열 이름, 범례, 색). 색은 열에 고정이라 test 분할이 없어도 나머지 색이 바뀌지 않는다.
PLOT_SERIES = (("train_loss", "train", "#257de0"),
               ("eval_loss_{kind}", "valid (eval_loss)", "#f47230"),
               ("test_loss_{kind}", "test", "#00b894"))


def plot_losses(rows, path, total_epochs, lp_epochs, kind, subtitle):
    """epoch별 train/valid/test 손실 곡선을 PNG로 저장한다. 학습 중 매 epoch 호출되어 같은 파일을 덮어쓴다."""
    ink, ink2, grid, rule = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    epochs = [r["epoch"] for r in rows]
    with matplotlib.rc_context({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"]}):
        fig = Figure(figsize=(9, 5.2), dpi=130, facecolor="white")
        ax = fig.add_axes((0.06, 0.11, 0.915, 0.67))
        top = 0.0
        for key, label, color in PLOT_SERIES:
            key = key.format(kind=kind)
            if key not in rows[0]:
                continue
            ys = [r[key] for r in rows]
            top = max(top, *ys)
            ax.plot(epochs, ys, color=color, lw=1.8, solid_capstyle="round", solid_joinstyle="round",
                    marker="o" if len(rows) == 1 else None, ms=7, label=f"{label}   {ys[-1]:.4f}")

        # best_model.pt가 저장된 epoch (= eval_loss 최저)
        best = [r for r in rows if r["saved"]][-1]
        bx, by = best["epoch"], best[f"eval_loss_{kind}"]
        ax.plot([bx], [by], "o", ms=9, mfc=PLOT_SERIES[1][2], mec="white", mew=2, zorder=5)
        ha = "left" if bx < 0.25 * total_epochs else "right" if bx > 0.75 * total_epochs else "center"
        below = by > 0.2 * top                           # 아래 공간이 없으면 위쪽에 적는다
        ax.annotate(f"best_model.pt   epoch {bx}   eval_loss {by:.4f}", (bx, by),
                    xytext=(0, -34 if below else 34), textcoords="offset points", ha=ha,
                    va="top" if below else "bottom", fontsize=9, color=ink,
                    arrowprops={"arrowstyle": "-", "color": rule, "lw": 0.8, "shrinkA": 2, "shrinkB": 7,
                                "relpos": ({"left": 0.0, "center": 0.5, "right": 1.0}[ha], 1.0 if below else 0.0)})

        if 0 < lp_epochs < total_epochs:                 # 1단계(헤드만) / 2단계(미세조정) 경계
            ax.axvline(lp_epochs + 0.5, color=rule, lw=0.8)
            for x, text in (((lp_epochs + 1) / 2, "stage 1: heads only"),
                            ((lp_epochs + total_epochs + 1) / 2, "stage 2: fine-tune backbone")):
                ax.text(x, 1.015, text, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                        fontsize=9, color=ink2)

        ax.set_xlim(0.5, total_epochs + 0.5)             # 축 범위를 고정해 갱신될 때 그림이 흔들리지 않게
        ax.set_ylim(0, top * 1.1)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, steps=[1, 2, 5, 10]))
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(rule)
        ax.tick_params(length=0, labelsize=9, labelcolor=ink2)
        ax.set_xlabel("epoch", fontsize=9, color=ink2)
        legend = ax.legend(loc="upper right", frameon=False, fontsize=9.5, labelcolor=ink, handlelength=1.6,
                           title=f"loss at epoch {epochs[-1]} / {total_epochs}", title_fontsize=9, alignment="left")
        legend.get_title().set_color(ink2)
        fig.text(0.06, 0.955, "Loss per epoch", fontsize=14, fontweight="semibold", color=ink, va="top")
        fig.text(0.06, 0.89, subtitle, fontsize=9, color=ink2, va="top")

        path = Path(path)
        tmp = path.with_name(path.stem + ".tmp" + path.suffix)
        try:                                             # 뷰어가 파일을 잡고 있어도 학습은 멈추지 않는다
            fig.savefig(tmp)
            os.replace(tmp, path)                        # 쓰다 만 파일이 보이지 않도록 한 번에 교체
        except OSError as e:
            print(f"[warn] loss curve not updated: {e}")


def cmd_train(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not args.no_amp
    torch.backends.cudnn.benchmark = True

    train_ds = FolderDataset(Path(args.data) / "train")
    valid_ds = FolderDataset(Path(args.data) / "valid", classes=train_ds.classes)
    # test 분할은 손실 곡선 확인용으로만 매 epoch 평가한다. best_model.pt 선택에는 쓰지 않는다.
    test_dir = Path(args.data) / "test"
    test_ds = FolderDataset(test_dir, classes=train_ds.classes) if test_dir.is_dir() else None
    print(f"classes: {train_ds.classes}")
    print(f"train {train_ds.counts()} | valid {valid_ds.counts()}"
          + (f" | test {test_ds.counts()}" if test_ds else ""))
    print(f"device: {device} | mixed precision (torch.amp): {'on' if amp else 'off'}")

    model = StickerClassifier(len(train_ds.classes), pretrained=ensure_pretrained(args.pretrained)).to(
        device, memory_format=torch.channels_last)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    tf = build_transform(train=True)
    steps_per_epoch = (len(train_ds) * args.passes) // args.batch_size
    total_epochs = args.lp_epochs + args.ft_epochs
    sel_key = "loss_balanced" if args.eval_loss == "balanced" else "loss_plain"

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    plot_path = Path(args.plot)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plot_subtitle = (f"train: per-head cross-entropy on augmented batches, label smoothing {args.label_smoothing:g}"
                     f"   |   valid, test: {'class-balanced' if args.eval_loss == 'balanced' else 'mean'} "
                     f"NLL of the 3-head ensemble")
    log_rows = []
    best = {"loss": float("inf"), "epoch": 0, "acc": 0.0}
    optimizer = scheduler = None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()

    for epoch in range(1, total_epochs + 1):
        if epoch == 1:                                   # 1단계: 헤드만 학습 (선형 프로브)
            model.freeze_backbone(True)
            optimizer = make_optimizer([(model.heads, args.lp_lr)], weight_decay=0.01)
            scheduler = warmup_cosine(optimizer, args.lp_epochs * steps_per_epoch, steps_per_epoch // 2)
        if epoch == args.lp_epochs + 1:                  # 2단계: stage2·3 미세조정
            model.freeze_backbone(False)
            optimizer = make_optimizer([(model.stages[2], args.ft_lr * 0.25), (model.stages[3], args.ft_lr),
                                        (model.heads, args.ft_lr * 5)], weight_decay=0.05)
            scheduler = warmup_cosine(optimizer, args.ft_epochs * steps_per_epoch, 2 * steps_per_epoch)
        stage = "LP" if epoch <= args.lp_epochs else "FT"

        model.train()
        loss_sum, n_steps = 0.0, 0
        for x, y in train_batches(train_ds, tf, args.batch_size, args.passes):
            x = x.to(device, non_blocking=True, memory_format=torch.channels_last)
            y = y.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)                        # (3, B, C)
            # 헤드별 교차 엔트로피의 평균. 앙상블 출력에 대한 손실은 따로 두지 않는다
            # (헤드들이 서로의 오차를 메우도록 학습되면 앙상블의 의미가 줄어듦).
            loss = F.cross_entropy(logits.flatten(0, 1), y.repeat(logits.shape[0]),
                                   label_smoothing=args.label_smoothing)
            if not torch.isfinite(loss):
                sys.exit("[error] loss is not finite")
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += loss.item()
            n_steps += 1

        ev = evaluate(model, valid_ds, device, amp)
        eval_loss = ev[sel_key]
        improved = eval_loss < best["loss"]
        if improved:                                     # eval_loss가 최저일 때만 best_model.pt 갱신
            best = {"loss": eval_loss, "epoch": epoch, "acc": ev["acc"]}
            torch.save({"model": model.state_dict(), "classes": train_ds.classes, "arch": "convnext_base",
                        "head_names": list(HEAD_NAMES), "img_size": IMG_SIZE, "epoch": epoch,
                        "eval_loss": eval_loss, "eval_loss_kind": args.eval_loss, "eval_acc": ev["acc"],
                        "seed": args.seed}, out_path)
        te = evaluate(model, test_ds, device, amp) if test_ds else None
        vram = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0.0
        heads = "/".join(f"{a:.2f}" for a in ev["head_acc"])
        print(f"epoch {epoch:02d}/{total_epochs} [{stage}] train_loss {loss_sum / n_steps:.4f} | "
              f"eval_loss {eval_loss:.4f} | eval_acc {ev['acc']:.3f} (heads {heads}) | "
              + (f"test_loss {te[sel_key]:.4f} | " if te else "")
              + f"peak VRAM {vram:.0f} MiB{'  <- best_model.pt saved' if improved else ''}")
        row = {"epoch": epoch, "stage": stage, "train_loss": round(loss_sum / n_steps, 5),
               "eval_loss_balanced": round(ev["loss_balanced"], 5),
               "eval_loss_plain": round(ev["loss_plain"], 5), "eval_acc": round(ev["acc"], 4)}
        if te:
            row.update({"test_loss_balanced": round(te["loss_balanced"], 5),
                        "test_loss_plain": round(te["loss_plain"], 5), "test_acc": round(te["acc"], 4)})
        row.update({"grad_scale": scaler.get_scale(), "peak_vram_mib": round(vram), "saved": int(improved)})
        log_rows.append(row)
        plot_losses(log_rows, plot_path, total_epochs, args.lp_epochs, args.eval_loss, plot_subtitle)   # 매 epoch 갱신

    with open(log_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(log_rows[0]))
        w.writeheader()
        w.writerows(log_rows)
    print(f"\ndone in {time.time() - t0:.0f}s | best eval_loss {best['loss']:.4f} "
          f"(epoch {best['epoch']}, eval_acc {best['acc']:.3f})")
    print(f"checkpoint: {out_path}\nlog: {log_path}\nloss curve: {plot_path}")


# --------------------------------------------------------------------------- 검증
def fit_text(text, max_width, scale, thickness, font=cv2.FONT_HERSHEY_SIMPLEX):
    while scale > 0.3 and cv2.getTextSize(text, font, scale, thickness)[0][0] > max_width:
        scale -= 0.05
    return scale


def annotate(img_bgr, pred_name, conf, gt_name=None, scale=2):
    """이미지 위쪽에 띠를 덧붙이고 cv2.putText로 예측 클래스를 적는다 (원본 내용은 가리지 않음)."""
    h, w = img_bgr.shape[:2]
    img = cv2.resize(img_bgr, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
    width = img.shape[1]
    label = DISPLAY_NAME.get(pred_name, pred_name)
    color = (40, 140, 40) if label == "NORMAL" else (40, 40, 200)       # 정상=초록, 불량=빨강 (BGR)
    banner = np.full((max(64, width // 7), width, 3), color, np.uint8)
    font, white = cv2.FONT_HERSHEY_SIMPLEX, (255, 255, 255)

    line1 = f"{label}  {conf * 100:.1f}%"
    s1 = fit_text(line1, width - 16, 0.85, 2)
    cv2.putText(banner, line1, (8, 28), font, s1, white, 2, cv2.LINE_AA)
    if gt_name is not None:
        line2 = f"GT: {DISPLAY_NAME.get(gt_name, gt_name)}  ({'correct' if gt_name == pred_name else 'WRONG'})"
        s2 = fit_text(line2, width - 16, 0.5, 1)
        cv2.putText(banner, line2, (8, 54), font, s2, white, 1, cv2.LINE_AA)
    return np.vstack([banner, img])


def make_grid(images, cols=5, pad=6):
    h, w = images[0].shape[:2]
    rows = math.ceil(len(images) / cols)
    grid = np.full((rows * (h + pad) + pad, cols * (w + pad) + pad, 3), 255, np.uint8)
    for i, im in enumerate(images):
        r, c = divmod(i, cols)
        y, x = pad + r * (h + pad), pad + c * (w + pad)
        grid[y:y + h, x:x + w] = cv2.resize(im, (w, h))
    return grid


def cmd_test(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not args.no_amp
    ckpt_path = Path(args.weights)
    if not ckpt_path.is_file():
        sys.exit(f"[error] checkpoint not found: {ckpt_path}  (run `python train_test.py train` first)")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    classes = ckpt["classes"]
    model = StickerClassifier(len(classes), pretrained=None)
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(device, memory_format=torch.channels_last).eval()

    ds = FolderDataset(Path(args.data) / args.split, classes=classes)
    print(f"checkpoint: {ckpt_path} (epoch {ckpt['epoch']}, eval_loss {ckpt['eval_loss']:.4f})")
    print(f"split: {args.split} {ds.counts()}")
    ev = evaluate(model, ds, device, amp)
    probs, y = ev["probs"], ev["labels"]
    pred = probs.argmax(1)

    n = len(classes)
    cm = torch.zeros(n, n, dtype=torch.long)
    for t, p in zip(y.tolist(), pred.tolist()):
        cm[t, p] += 1
    print(f"\naccuracy {ev['acc']:.4f} ({int((pred == y).sum())}/{len(ds)}) | "
          f"loss {ev['loss_plain']:.4f} | class-balanced loss {ev['loss_balanced']:.4f}")
    print("per-head accuracy: " + ", ".join(f"{h} {a:.3f}" for h, a in zip(HEAD_NAMES, ev["head_acc"])))
    print("\nconfusion matrix (rows = ground truth, cols = prediction)")
    width = max(len(c) for c in classes)
    print(" " * (width + 2) + "  ".join(f"{DISPLAY_NAME.get(c, c)[:8]:>8s}" for c in classes))
    per_class = {}
    for i, c in enumerate(classes):
        print(f"{c:<{width}s}  " + "  ".join(f"{int(v):8d}" for v in cm[i]))
        tp = int(cm[i, i])
        per_class[c] = {"precision": tp / max(1, int(cm[:, i].sum())), "recall": tp / max(1, int(cm[i].sum()))}
    for c, m in per_class.items():
        print(f"  {c}: precision {m['precision']:.3f}, recall {m['recall']:.3f}")

    out_dir = Path(args.out) / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jpg"):
        old.unlink()
    annotated, records = [], []
    for i in range(len(ds)):
        p, t = int(pred[i]), int(y[i])
        conf = float(probs[i, p])
        vis = annotate(ds.bgr[i], classes[p], conf, gt_name=classes[t])
        tag = "ok" if p == t else "WRONG"
        name = f"{i:03d}_{tag}_{DISPLAY_NAME.get(classes[p], classes[p]).split()[0].lower()}.jpg"
        write_image(out_dir / name, vis)
        annotated.append(vis)
        records.append({"file": ds.paths[i].name, "output": name, "ground_truth": classes[t],
                        "prediction": classes[p], "confidence": round(conf, 4), "correct": p == t})
    write_image(out_dir / "summary.jpg", make_grid(annotated))
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({"split": args.split, "accuracy": ev["acc"], "loss": ev["loss_plain"],
                   "loss_balanced": ev["loss_balanced"], "confusion_matrix": cm.tolist(), "classes": classes,
                   "per_class": per_class, "predictions": records}, f, ensure_ascii=False, indent=2)
    print(f"\nannotated images: {out_dir}  ({len(annotated)} files + summary.jpg, metrics.json)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("train", help="학습")
    tr.add_argument("--data", default=str(DATA_DIR))
    tr.add_argument("--pretrained", default=str(PRETRAINED), help="사전학습 가중치 경로 (없으면 자동 다운로드)")
    tr.add_argument("--out", default=str(BEST_PATH), help="best_model.pt 저장 경로")
    tr.add_argument("--log", default=str(RESULT_DIR / "train_log.csv"))
    tr.add_argument("--plot", default=str(RESULT_DIR / "loss_curve.png"), help="손실 곡선 PNG (epoch마다 갱신)")
    tr.add_argument("--lp-epochs", type=int, default=10, help="1단계(헤드만) epoch 수")
    tr.add_argument("--ft-epochs", type=int, default=20, help="2단계(미세조정) epoch 수")
    tr.add_argument("--passes", type=int, default=4, help="epoch당 학습 데이터 반복 횟수")
    tr.add_argument("--batch-size", type=int, default=16)
    tr.add_argument("--lp-lr", type=float, default=1e-3)
    tr.add_argument("--ft-lr", type=float, default=2e-5, help="stage3 학습률 (stage2는 0.25배, 헤드는 5배)")
    tr.add_argument("--label-smoothing", type=float, default=0.1)
    tr.add_argument("--eval-loss", choices=["balanced", "plain"], default="balanced",
                    help="best_model.pt 선택 기준: 클래스 균형 평균(기본) 또는 단순 평균")
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--no-amp", action="store_true", help="mixed precision 끄기")
    tr.set_defaults(func=cmd_train)

    te = sub.add_parser("test", help="검증")
    te.add_argument("--data", default=str(DATA_DIR))
    te.add_argument("--weights", default=str(BEST_PATH))
    te.add_argument("--split", default="test", choices=["train", "valid", "test"])
    te.add_argument("--out", default=str(RESULT_DIR))
    te.add_argument("--no-amp", action="store_true")
    te.set_defaults(func=cmd_test)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
