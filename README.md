# SmoothModal

多模态大模型（MLLM）的训练后量化实验代码库。

本仓库由原临时目录 `111` 整理而来，作为后续开发的**唯一主仓**。仓库名 **SmoothModal** 指代本代码工程，**不等同于**已有算法名 MAS-Quant；仓库内仍保留并演进 modality-aware smoothing / AdaMAS 等相关实现。

## 当前范围

- 主路径：Qwen2.5-VL（3B / 7B）PTQ 训练与 RealWorldQA 等评测
- 相关扩展：AdaMAS（软路由、模态 loss 加权）、混合精度、可选 ViT fake-quant
- 其它架构骨架：Qwen2.5-Omni、MiniCPM-V（按需使用）
- 多模态评测依赖 **`lmms-eval`（pip）**，仓库内不 vendored `lm_eval`

> 后续 InternVL 等适配将**只在本仓库**以旁路方式增加，不再依赖 `EfficientAI/masquant`。

## 目录结构

```text
smoothmodal/
├── main.py                      # 训练 / 评测入口
├── generate_act_scale_shift.py  # 生成 act_scales
├── custom_dataset.py            # 校准数据（默认指向 hf_home 下 COCO）
├── models/                      # 模型加载、评测包装、Quant DecoderLayer
├── quantize/                    # 量化核心
├── scripts/                     # 可复现实验脚本
├── examples/                    # 示例命令
├── paper/                       # 论文插图（可选）
├── requirements.txt
└── pyproject.toml
```

不入库（可再生成 / 本地数据）：

| 路径 | 说明 |
|------|------|
| `cache/` / `act_scales/` / `outputs_*/` / `log/` | 运行产物 |
| `lm_eval/` | 不使用；请 `pip install lmms-eval` |
| COCO json / 图像 | 放在 `HF_HOME` 数据盘，见下 |

## 校准数据（COCO）

默认读取（可用环境变量覆盖）：

```text
JSON : /root/autodl-tmp/hf_home/datasets/coco/sharegpt4v_coco_only.json
IMAGE: /root/autodl-tmp/hf_home/datasets/coco/train2017/
# JSON 内 image 字段形如 coco/train2017/xxxx.jpg
# 拼接前缀: file:///root/autodl-tmp/hf_home/datasets/
```

```bash
export SMOOTHMODAL_COCO_JSON=/root/autodl-tmp/hf_home/datasets/coco/sharegpt4v_coco_only.json
export SMOOTHMODAL_COCO_DATA_ROOT=/root/autodl-tmp/hf_home/datasets
```

## 环境

```bash
conda activate masquant   # 或自建 smoothmodal 环境
cd /root/autodl-tmp/quantization/smoothmodal
pip install -e .
pip install lmms-eval
```

```bash
export HF_HOME=/root/autodl-tmp/hf_home
export inference_mode=split_scales
export API_TYPE=dummy
```

## 快速开始

```bash
python generate_act_scale_shift.py \
  --model Qwen/Qwen2.5-VL-7B-Instruct \
  --dataset-type text-vision \
  --nsamples 128

bash scripts/train_eval_qwen7b_adamas_C_mp_vit.sh
```

## 设计约定

1. 本仓库是主仓；新实验只在这里改。
2. Qwen 路径保持可复现。
3. 新模型用旁路，少动 `QuantLinear` 公式。
4. ckpt / log / cache / act_scales 不入库。

## License

见原项目约定（MIT）。
