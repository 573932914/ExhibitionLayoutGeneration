#!/bin/bash
# scripts/run_train.sh

# 1. 加载 conda 命令
source ~/miniconda3/etc/profile.d/conda.sh

# 2. 激活指定环境
conda activate hall3.11

# 3. 进入工作目录
cd /data/hall/ExhibitionLayoutGeneration || exit 1

# 4. 设置 PYTHONPATH，确保内部模块能被找到
export PYTHONPATH=$(pwd):$PYTHONPATH

# 5. 运行训练脚本
python trainers/train_division.py

# 6. 运行推理脚本
python trainers/infer_division.py