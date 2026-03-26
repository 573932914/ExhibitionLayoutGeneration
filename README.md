project_name/
│
├── configs/                # 配置文件（强烈建议）
│   ├── model.yaml
│   ├── train.yaml
│   └── dataset.yaml
│
├── data/                   # 数据（一般不提交到git）
│   ├── raw/                # 原始数据
│   ├── processed/          # 预处理后数据
│   └── splits/             # train/val/test划分
│
├── datasets/               # 数据加载逻辑
│   ├── __init__.py
│   ├── floorplan_dataset.py
│   └── transforms.py
│
├── models/                 # 模型结构
│   ├── __init__.py
│   ├── diffusion.py
│   ├── unet.py
│   └── graph_transformer.py
│
├── trainers/               # 训练逻辑
│   ├── __init__.py
│   ├── trainer.py
│   └── scheduler.py
│
├── losses/                 # 损失函数
│   ├── __init__.py
│   └── diffusion_loss.py
│
├── utils/                  # 工具函数
│   ├── logger.py
│   ├── metrics.py
│   └── visualization.py
│
├── scripts/                # 入口脚本
│   ├── train.py
│   ├── sample.py
│   └── evaluate.py
│
├── checkpoints/            # 模型权重
│   └── *.pt
│
├── outputs/                # 输出结果
│   ├── images/
│   ├── logs/
│   └── samples/
│
├── notebooks/              # 实验分析（可选）
│
├── requirements.txt
├── README.md
└── main.py（可选）