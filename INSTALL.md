# Installation

## Requirements

- Linux + CUDA GPU
- Python ≥ 3.8（推荐 3.10）
- 显存：3B ≥12GB；7B ≥24GB

## Setup

```bash
cd /root/autodl-tmp/quantization/smoothmodal
conda create -n smoothmodal python=3.10 -y
conda activate smoothmodal

pip install --upgrade pip
pip install -e .
pip install -r requirements.txt
pip install flash-attn --no-build-isolation
pip install lmms-eval
```

也可继续使用已有 `masquant` conda 环境。

## 校准数据

不需要仓库内 `dataset/` 或 `download_coco_128.py`。默认使用：

- `/root/autodl-tmp/hf_home/datasets/coco/sharegpt4v_coco_only.json`
- `/root/autodl-tmp/hf_home/datasets/coco/train2017/`

可用 `SMOOTHMODAL_COCO_JSON` / `SMOOTHMODAL_COCO_DATA_ROOT` 覆盖。

## 环境变量

```bash
export HF_HOME=/root/autodl-tmp/hf_home
export inference_mode=split_scales
export API_TYPE=dummy
```
