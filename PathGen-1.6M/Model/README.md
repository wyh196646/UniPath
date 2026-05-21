# Model 使用说明

这个目录原本只说明 PathGen-CLIP 的加载方式。当前项目已经在 PathGen-CLIP 外面加入 UniPath adapter，用于统一病理图像理解和生成。

## 两条图像特征路径

### 1. 原生 PathGen-CLIP zero-shot 路径

```text
image -> frozen PathGen-CLIP ViT -> CLS -> frozen visual_projection -> image embedding
text  -> frozen PathGen-CLIP text encoder -> frozen text_projection -> text embedding
```

这条路径不经过 UniPath adapter。当前 Stage 1/2/3 都不会更新原生 CLIP 参数，所以它应该保持原始 PathGen-CLIP 的 zero-shot 能力。

### 2. UniPath adapter 路径

```text
image -> frozen PathGen-CLIP ViT -> middle patch tokens
middle patch tokens -> trainable interactive adapter -> delta
frozen CLIP image embedding + delta -> adapted image embedding
```

这条路径用于 Stage 1 的 semantic matching、Stage 2 的生成条件学习，以及测试训练后 adapter 是否带来更好的图文对齐。

## 训练阶段

### Stage 1

目标：训练 pathology interactive adapter。

输入：

- 病理 patch 图像
- 对应 caption

开放参数：

- `interactive_adapter`

冻结参数：

- 完整 PathGen-CLIP ViT
- PathGen-CLIP text encoder
- `visual_projection`
- `text_projection`
- Stage-2 condition projection heads

损失：

```text
L = lambda_match * semantic_matching_loss
  + lambda_anchor * frozen_clip_anchor_loss
```

### Stage 2

目标：把理解模型和 Stable Diffusion 生成条件统一起来。

开放参数：

- `interactive_adapter`
- `visual_condition_proj`
- `caption_seq_proj`
- UNet 指定范围参数，默认 cross-attention

冻结参数：

- 完整 PathGen-CLIP
- VAE
- UNet 非指定范围参数

输出条件：

```text
visual_condition: [B, 77, 768]
text_condition:   [B, 77, 768]
```

推理生成时只输入 caption，模型用冻结 CLIP text encoder + `caption_seq_proj` 构造 Stable Diffusion condition。

### Stage 3

目标：用 Stage 2 生成的反馈样本继续训练 adapter。训练逻辑复用 Stage 1，UNet 不更新。

## 快速加载 PathGen-CLIP baseline

```python
from transformers import CLIPModel, AutoProcessor

model = CLIPModel.from_pretrained("jamessyx/pathgenclip-vit-large-patch14-hf")
processor = AutoProcessor.from_pretrained("jamessyx/pathgenclip-vit-large-patch14-hf")
```

## 零样本测试

推荐使用仓库根目录的 `test.py`。

测试原始 PathGen-CLIP：

```bash
cd /home/yuhaowang/project/UniPath/PathGen-1.6M

python test.py \
  --image_dir /data/yuhaowang/pathology_evaluation/BACH/ICIAR2018_BACH_Challenge/BACH_photo \
  --label_csv /data/yuhaowang/pathology_evaluation/BACH/final_processed_microscopy_data.csv \
  --adapter_mode native
```

测试 Stage 1 checkpoint，并同时比较 native CLIP 和 adapter：

```bash
python test.py \
  --checkpoint_dir /data/yuhaowang/UniPath/stage1/final \
  --image_dir /data/yuhaowang/pathology_evaluation/BACH/ICIAR2018_BACH_Challenge/BACH_photo \
  --label_csv /data/yuhaowang/pathology_evaluation/BACH/final_processed_microscopy_data.csv \
  --adapter_mode both
```

如果 `native_clip` 不掉而 `unipath_adapter` 掉，说明原生 CLIP 没有坍缩，是 adapter embedding 对当前 zero-shot 分类任务没有泛化好。如果两者都掉，优先检查是否加载了旧 checkpoint、图像预处理、CSV 标签和 prompt 是否一致。
