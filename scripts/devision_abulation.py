import os
from trainers.train_division import train
from trainers.infer_division import inference


def run_experiment(param_name, values):
    """
    param_name: str，例如 "rep_weight"
    values: list，例如 [0.01, 0.1, 1, 10]
    """
    for v in values:
        # ===== 构造路径 =====
        tag = f"{param_name}_{v:.0e}" if isinstance(v, float) else f"{param_name}_{v}"
        
        model_path = f"checkpoints/division_model/{param_name}_ablation/{tag}"
        output_path = f"outputs/division/{param_name}_ablation/{tag}"

        os.makedirs(model_path, exist_ok=True)
        os.makedirs(output_path, exist_ok=True)

        print(f"\n===== Running {param_name} = {v} =====")

        # ===== 训练 =====
        train(
            model_path=model_path,
            **{param_name: v}   # ⭐ 核心：动态传参
        )

        # ===== 推理 =====
        inference(
            model_path=os.path.join(model_path, "best.pth"),
            output_path=output_path,
        )


if __name__ == "__main__":

    run_experiment(
        "rep_weight",
        [10 ** (i - 2) for i in range(5)]
    )