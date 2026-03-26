# 数据集路径
DATA_PATH = "data/preprocessed"

# 训练参数
RESUM = False
BATCH_SIZE = 1024
EPOCHS = 200
LR = 1e-4
STEP_SIZE = 10
GAMMA = 0.5

# Early stopping
PATIENCE = 10

# 模型保存路径
MODEL_PATH = "checkpoints/division_model/main/"

# Loss 相关超参数
POS_WEIGHT = 5.0  # BCE 正样本权重

# 统计信息路径
STAT_PATH = "data/statistics.npz"
