# PathGen-UniPath

这个仓库原本包含 PathGen-1.6M 数据、PathGen-CLIP 模型使用示例、patch 抽取、WSI 分类等代码；当前主线是在 PathGen-CLIP 上继续构建 **UniPath：统一病理图像理解和生成**。

当前 UniPath 版本的核心目标是：

- 保留 PathGen-CLIP 原有 zero-shot 能力。
- 不再做癌种监督分类，不使用 `category_token`、`category_head` 或癌种 CE loss。
- 冻结完整原生 CLIP，包括 ViT、text encoder、`visual_projection`、`text_projection` 和 `logit_scale`。
- 只训练一个插在视觉中间特征上的 pathology interactive adapter，让它读取冻结 ViT 的 patch token。
- 通过 semantic matching loss 学习更细粒度的图文对齐，同时用 frozen-CLIP anchor 防止 adapter embedding 偏离原始 CLIP 太远。
- Stage 2 再把 interactive token 对齐到 caption token 条件空间，用于 Stable Diffusion UNet 生成病理图像。

一句话概括：**原生 CLIP 作为稳定底座不动，UniPath 只在旁边训练一个可插拔 adapter 和生成条件头。**

## 目录结构

| 路径 | 作用 |
|---|---|
| `Data/` | PathGen-1.6M 数据说明和样例下载入口 |
| `Model/` | PathGen-CLIP / UniPath 模型使用说明 |
| `Patch_selection/` | 从 WSI 中抽取代表性 patch 的工具 |
| `WSI_classification/` | 独立 WSI 分类实验代码，不参与 UniPath 三阶段训练 |
| `Zero-shot_classification/` | 原始外部 zero-shot 分类评估脚本 |
| `finetune/` | 当前 UniPath 主训练、生成、评估代码 |
| `test.py` | 当前推荐的轻量 zero-shot 测试脚本，可比较 native CLIP 和 UniPath adapter |

## 当前模型结构

```text
输入图像 image
  -> 冻结 PathGen-CLIP ViT
       输出:
         CLS token hidden state
         中间层 patch tokens
         最后一层 patch tokens

  -> 原生 CLIP 路径:
       visual_projection(CLS)
       normalize
       = base_image_embeds

  -> UniPath adapter 路径:
       learnable interactive queries
       cross-attention 读取中间层 patch tokens
       输出 interactive_tokens: [B, 77, vit_dim]
       mean pool + delta projection
       adapted_image_embeds = normalize(base_visual_feat + residual_scale * delta)

输入文本 caption
  -> 冻结 PathGen-CLIP text encoder
  -> text_projection(pooler/eos)
  -> normalize
  = text_embeds

生成条件:
  visual_condition = visual_condition_proj(interactive_tokens)      # [B, 77, 768]
  text_condition   = caption_seq_proj(text_token_hidden_states)     # [B, 77, 768]
```

其中 `77` 来自 CLIP tokenizer 的最大 token 长度。Stable Diffusion v1.5 的 cross-attention dim 是 `768`，所以 Stage 2 中的两个 condition head 都会投影到 `[B, 77, 768]`。

## 参数冻结和开放

### 永久冻结的原生 CLIP 参数

所有阶段都会冻结这些模块：

- `vit_embeddings`
- `vit_pre_layernorm`
- `vit_encoder_layers`
- `vit_post_layernorm`
- `visual_projection`
- `text_encoder`
- `text_projection`
- `logit_scale`

这意味着：**训练不会改动原始 PathGen-CLIP 的 zero-shot 路径**。如果用 `use_adapter=False` 做 zero-shot，结果应该等价于原始 PathGen-CLIP。

### Stage 1 训练参数

Stage 1 只训练：

- `interactive_adapter.queries`
- adapter 内部 cross-attention / FFN / norm
- adapter 的 `delta_proj`
- adapter 的 `residual_scale`

Stage 1 不训练：

- 完整 CLIP
- `visual_condition_proj`
- `caption_seq_proj`
- Stable Diffusion 组件

### Stage 2 训练参数

Stage 2 从 Stage 1 checkpoint 继续，训练：

- interactive adapter
- `visual_condition_proj`
- `caption_seq_proj`
- UNet 中由 `--unet_train_scope` 指定的参数，默认 `xattn`

Stage 2 冻结：

- 完整 CLIP
- VAE
- UNet 非指定范围参数

### Stage 3 训练参数

Stage 3 复用 Stage 1 训练逻辑，在真实样本 + 反馈生成样本上继续训练 interactive adapter。UNet 不在 Stage 3 更新，只从 Stage 2 复制到最终推理目录。

## 三阶段计算流程

### Stage 1: 理解 adapter 训练

输入：

- `pixel_values`: CLIP 归一化后的病理 patch
- `caption`: 图像对应的文本描述

前向：

```text
image -> frozen ViT -> CLS + mid patch tokens
CLS -> frozen visual_projection -> base_image_embeds
mid patch tokens -> interactive adapter -> delta + interactive_tokens
base + delta -> adapted_image_embeds
caption -> frozen text encoder/projection -> matching_text_embeds
```

损失：

```text
L_stage1 = lambda_match * SemanticMatching(adapted_image_embeds, matching_text_embeds)
         + lambda_anchor * (1 - cosine(adapted_image_embeds, base_image_embeds))
```

`SemanticMatching` 不是 hard InfoNCE。它先用 batch 内文本 embedding 的相似度构造 soft label：

```text
soft_target_ij = softmax(text_i dot text_j / target_temperature)
```

然后监督 image-to-text 和 text-to-image logits。这样适合病理数据，因为 batch 里很多 patch 语义相近，简单把其他样本都当负样本会过于粗暴。

### Stage 2: 理解 + 扩散联合训练

输入：

- `pixel_values_clip`: 给 CLIP/adapter 的图像
- `pixel_values_vae`: 给 VAE 编码 latent 的图像
- `caption`: 文本描述

前向：

```text
图像侧:
  image -> frozen ViT -> interactive adapter
  interactive_tokens -> visual_condition_proj -> tokens_cond_sd [B, 77, 768]

文本侧:
  caption -> frozen text encoder last_hidden_state
  caption_seq_proj -> text_tokens_cond_sd [B, 77, 768]

扩散侧:
  pixel_values_vae -> frozen VAE -> latent
  latent + noise + timestep + tokens_cond_sd -> UNet -> noise_pred
```

损失：

```text
L_stage2 = lambda_u * L_understanding
         + lambda_cond_align * condition_alignment_loss(tokens_cond_sd, text_tokens_cond_sd)
         + lambda_diff * diffusion_mse(noise_pred, noise)
```

其中：

```text
L_understanding = lambda_match * SemanticMatching
                + lambda_anchor * frozen-CLIP anchor
```

关键点：训练 UNet 时用的是图像侧 condition，但同时强制图像侧 condition 和文本侧 condition 对齐。推理生成时没有输入图像，就可以直接用 caption 走文本侧 condition。

### Stage 3: 显式反馈再训练

流程：

```text
Stage 2 checkpoint
  -> generate_feedback_dataset.py 生成候选图像
  -> 用语义相似度筛选，形成 augmented_train.json
  -> train_unipath_stage3.py 复用 Stage 1 loss 继续训练 adapter
  -> 复制 Stage 2 UNet 到最终 inference_final/
```

当前版本已经移除癌种分类器，所以 feedback 里的 classifier score 只保留为兼容字段，不再作为真正的癌种监督。

## Stage 1 会不会导致 CLIP zero-shot 坍缩？

按现在的代码逻辑，**原生 CLIP 路径不会被 Stage 1 训练坍缩**，原因很直接：

1. ViT 冻结。
2. text encoder 冻结。
3. `visual_projection` 冻结。
4. `text_projection` 冻结。
5. optimizer 只拿到 interactive adapter 参数。

所以如果你在 zero-shot 时使用：

```python
model.encode_image(pixel_values, use_adapter=False)
```

这条路径就是原始 PathGen-CLIP CLS embedding，不会因为 Stage 1 更新而变差。

但如果你测试时使用：

```python
model.encode_image(pixel_values, use_adapter=True)
```

那么测到的是 adapter-enhanced embedding。这个 embedding 可能变好，也可能因为数据域、学习率、训练步数、prompt 设计或 semantic matching 目标不稳定而下降。现在代码用 `lambda_anchor` 把它拉回 frozen CLIP embedding 附近，目的就是降低 adapter 路径掉点风险。

最推荐的排查方法是用 `test.py --adapter_mode both` 同时输出：

- `native_clip`: 原生 PathGen-CLIP 零样本路径
- `unipath_adapter`: Stage 1 训练后的 adapter 路径

如果 `native_clip` 不掉、`unipath_adapter` 掉，说明 CLIP 没坍缩，是 adapter 学到的 residual 不适合当前 zero-shot 任务。如果两者都掉，通常是加载了旧 checkpoint、图像预处理/label/prompt 不一致，或者测试脚本实际走了被旧训练改过的 CLIP 权重。

## 安装

```bash
cd /home/yuhaowang/project/UniPath/PathGen-1.6M/finetune
pip install -r requirements_diffusion.txt
```

主要依赖包括 PyTorch、`transformers`、`diffusers`、`torchvision`、`accelerate`、`pandas`、`scikit-learn` 等。

## 数据格式

训练 JSON 是一个 list，每条记录建议包含：

```json
{
  "wsi_id": "TCGA-XX-XXXX",
  "position": ["12345", "67890"],
  "caption": "A pathology patch showing malignant epithelial cells...",
  "category": "TCGA-BRCA"
}
```

默认图像路径规则：

```text
<image_dir>/<wsi_id>_<x>_<y>.png
```

如果记录里有 `image_path`，会优先使用 `image_path`。`category` 现在只作为兼容字段保留，不参与训练 loss。

## 一键三阶段训练

```bash
cd /home/yuhaowang/project/UniPath/PathGen-1.6M/finetune

export DATA_ROOT=/data/yuhaowang
export JSON_PATH=${DATA_ROOT}/PathGen-1.6M_with_category.json
export IMAGE_DIR=${DATA_ROOT}/PathGen
export OUTPUT_ROOT=/data/yuhaowang/UniPath
export BASE_MODEL=runwayml/stable-diffusion-v1-5
export CLIP_MODEL=jamessyx/pathgenclip-vit-large-patch14-hf
export NGPU=8

bash scripts/run_unipath_three_stage.sh
```

输出目录：

```text
${OUTPUT_ROOT}/stage1/final/model.pt
${OUTPUT_ROOT}/stage2/final/model.pt
${OUTPUT_ROOT}/stage2/final/unet/
${OUTPUT_ROOT}/feedback_stage3/augmented_train.json
${OUTPUT_ROOT}/stage3/final/model.pt
${OUTPUT_ROOT}/inference_final/model.pt
${OUTPUT_ROOT}/inference_final/unet/
```

`scripts/run_unipath_three_stage.sh` 仍会生成 `correlation/category_map.json`，这是为了兼容旧脚本路径；当前训练不会使用癌种分类。

快速冒烟测试：

```bash
TRAIN_DATA_RATIO=0.01 \
STAGE1_EPOCHS=1 STAGE2_EPOCHS=1 STAGE3_EPOCHS=1 \
FEEDBACK_MAX_PROMPTS=16 FEEDBACK_IMAGES_PER_PROMPT=1 \
bash scripts/run_unipath_three_stage.sh
```

## 分阶段训练

### Stage 1

```bash
cd /home/yuhaowang/project/UniPath/PathGen-1.6M/finetune

torchrun --standalone --nproc_per_node=8 train_unipath_stage1.py \
  --json_path /data/yuhaowang/PathGen-1.6M_with_category.json \
  --image_dir /data/yuhaowang/PathGen \
  --output_dir /data/yuhaowang/UniPath/stage1 \
  --clip_model jamessyx/pathgenclip-vit-large-patch14-hf \
  --epochs 10 \
  --batch_size 96 \
  --learning_rate 5e-4 \
  --mixed_precision bf16 \
  --lambda_match 0.50 \
  --lambda_anchor 0.05 \
  --temperature 0.07 \
  --target_temperature 0.07
```

单独脚本：

```bash
NGPU=8 bash scripts/train_stage1.sh
```

### Stage 2

```bash
cd /home/yuhaowang/project/UniPath/PathGen-1.6M/finetune

torchrun --standalone --nproc_per_node=8 train_unipath_stage2.py \
  --json_path /data/yuhaowang/PathGen-1.6M_with_category.json \
  --image_dir /data/yuhaowang/PathGen \
  --stage1_dir /data/yuhaowang/UniPath/stage1/final \
  --base_model runwayml/stable-diffusion-v1-5 \
  --output_dir /data/yuhaowang/UniPath/stage2 \
  --vae_resolution 512 \
  --epochs 5 \
  --batch_size 16 \
  --learning_rate 1e-5 \
  --unet_train_scope xattn \
  --unet_learning_rate 1e-5 \
  --mixed_precision bf16 \
  --lambda_u 0.20 \
  --lambda_cond_align 0.25 \
  --lambda_diff 0.55 \
  --lambda_match 0.50 \
  --lambda_anchor 0.05 \
  --target_temperature 0.07
```

`--unet_train_scope` 可选：

| 值 | 含义 |
|---|---|
| `xattn` | 训练 UNet 交叉注意力层，推荐默认 |
| `xattn_kv` | 只训练交叉注意力 K/V 投影 |
| `full` | 训练整个 UNet，显存需求最高 |

单独脚本：

```bash
NGPU=8 bash scripts/train_stage2.sh
```

### Feedback + Stage 3

```bash
cd /home/yuhaowang/project/UniPath/PathGen-1.6M/finetune

python generate_feedback_dataset.py \
  --json_path /data/yuhaowang/PathGen-1.6M_with_category.json \
  --image_dir /data/yuhaowang/PathGen \
  --checkpoint_dir /data/yuhaowang/UniPath/stage2/final \
  --base_model runwayml/stable-diffusion-v1-5 \
  --output_dir /data/yuhaowang/UniPath/feedback_stage3 \
  --max_prompts 256 \
  --num_images_per_prompt 1 \
  --keep_top_percent 30 \
  --mixed_precision bf16

torchrun --standalone --nproc_per_node=8 train_unipath_stage3.py \
  --json_path /data/yuhaowang/UniPath/feedback_stage3/augmented_train.json \
  --image_dir /data/yuhaowang/PathGen \
  --init_checkpoint_dir /data/yuhaowang/UniPath/stage2/final \
  --output_dir /data/yuhaowang/UniPath/stage3 \
  --epochs 5 \
  --batch_size 64 \
  --learning_rate 5e-4 \
  --mixed_precision bf16 \
  --lambda_match 0.50 \
  --lambda_anchor 0.05 \
  --target_temperature 0.07
```

单独脚本：

```bash
bash scripts/run_feedback_stage3.sh
```

## 文本生成病理图像

```bash
cd /home/yuhaowang/project/UniPath/PathGen-1.6M/finetune

python sample_unipath.py \
  --checkpoint_dir /data/yuhaowang/UniPath/inference_final \
  --base_model runwayml/stable-diffusion-v1-5 \
  --output_dir ./samples \
  --caption "A breast carcinoma histopathology patch with malignant epithelial nests, high nuclear atypia, and desmoplastic stroma." \
  --num_images 4 \
  --num_steps 30 \
  --guidance_scale 7.0
```

这里不会使用 Stable Diffusion 自带 text encoder。caption 先进入冻结 PathGen-CLIP text encoder，再通过 `caption_seq_proj` 得到 UNet cross-attention condition。

## Zero-shot 测试

### 原始 PathGen-CLIP baseline

```bash
cd /home/yuhaowang/project/UniPath/PathGen-1.6M

python test.py \
  --image_dir /data/yuhaowang/pathology_evaluation/BACH/ICIAR2018_BACH_Challenge/BACH_photo \
  --label_csv /data/yuhaowang/pathology_evaluation/BACH/final_processed_microscopy_data.csv \
  --adapter_mode native \
  --batch_size 32 \
  --mixed_precision bf16
```

### Stage 1 checkpoint: 同时比较 native CLIP 和 adapter

```bash
python test.py \
  --checkpoint_dir /data/yuhaowang/UniPath/stage1/final \
  --image_dir /data/yuhaowang/pathology_evaluation/BACH/ICIAR2018_BACH_Challenge/BACH_photo \
  --label_csv /data/yuhaowang/pathology_evaluation/BACH/final_processed_microscopy_data.csv \
  --adapter_mode both \
  --batch_size 32 \
  --mixed_precision bf16
```

默认 BACH 标签映射是：

```text
A=Benign,B=InSitu,C=Invasive,D=Normal
```

如果你的 CSV 或任务标签不同，可以传：

```bash
python test.py \
  --label_map "0=normal,1=tumor" \
  --label_col label \
  --prompt_template "An H&E pathology image of {label}" \
  ...
```

## 常用环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| `NGPU` | `8` | 单节点 GPU 数 |
| `MIXED_PRECISION` | `bf16` | `bf16`、`fp16` 或 `no` |
| `TRAIN_DATA_RATIO` | `1.0` | 全局训练数据采样比例 |
| `STAGE1_LR` | `5e-4` | Stage 1 adapter 学习率 |
| `STAGE2_LR` | `1e-5` | Stage 2 adapter / condition head 学习率 |
| `UNET_TRAIN_SCOPE` | `xattn` | Stage 2 UNet 训练范围 |
| `UNET_LR` | 同 `STAGE2_LR` | UNet 学习率 |
| `STAGE3_LR` | `5e-4` | Stage 3 adapter 学习率 |
| `NCCL_NVLS_ENABLE` | `0` | H20 等机器建议保持为 0 |

## 注意事项

- 新 checkpoint 必须包含 `model.pt` 和 `model_config.json`；Stage 2 或 `inference_final` 还需要 `unet/`。
- 旧的 category-token checkpoint 不能直接当成当前 adapter checkpoint 继续训练。
- `--corr_dir` 只在 feedback/evaluation 中用于读取 `category_map.json` 做分组和评估；Stage 1/2/3 训练入口已经不再接收这个参数。
- `--category` 和 classifier-score 相关字段只保留在生成/反馈文件中作为兼容元数据；当前主训练逻辑不使用癌种分类。
- 如果你怀疑 zero-shot 掉点，先跑 `test.py --adapter_mode both`。这能立刻区分“原生 CLIP 是否真的坍缩”和“adapter 路径是否没有泛化”。
# UniPath
