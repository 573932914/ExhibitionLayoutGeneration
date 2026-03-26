import os
import time
import torch
from tqdm import tqdm
from torch.utils.data import DataLoader, random_split
from torch import optim
from datasets.hallfloorplan_devision_dataset import DevisionDataset
from models.division_model import DivisionModel
import torch.nn as nn
from configs.division_config import (
    DATA_PATH,
    BATCH_SIZE,
    LR,
    STEP_SIZE,
    GAMMA,
    EPOCHS,
    PATIENCE,
    MODEL_PATH,
    RESUM,
    POS_WEIGHT,
)


def train(
    data_path=DATA_PATH,
    batch_size=BATCH_SIZE,
    lr=LR,
    step_size=STEP_SIZE,
    gamma=GAMMA,
    epochs=EPOCHS,
    patience=PATIENCE,
    model_path=MODEL_PATH,
    resume=RESUM,
):
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        raise Exception("No GPU found")

    # 打印配置
    print(
        f"Data path: {data_path}\n"
        f"Batch size: {batch_size}\n"
        f"Learning rate: {lr}\n"
        f"Step size: {step_size}\n"
        f"Gamma: {gamma}\n"
        f"Epochs: {epochs}\n"
        f"Patience: {patience}\n"
        f"Model path: {model_path}\n"
        f"Resume: {resume}\n"
    )

    # 数据集
    dataset = DevisionDataset(data_path)
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_set, val_set = random_split(dataset, [train_size, val_size])
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    # 模型、优化器、scheduler
    model = DivisionModel().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=step_size, gamma=gamma
    )

    # 损失
    criterion = nn.BCELoss().to(device)

    # 保存目录
    os.makedirs(model_path, exist_ok=True)

    # 尝试加载最后的 checkpoint
    start_epoch = 0
    best_val_loss = float("inf")
    counter = 0

    if resume:
        checkpoint_files = [f for f in os.listdir(model_path) if f.endswith(".pth")]
        if checkpoint_files:
            checkpoint_files = sorted(
                checkpoint_files,
                key=lambda x: (
                    int(x.replace("epoch_", "").replace(".pth", ""))
                    if "epoch_" in x
                    else -1
                ),
            )
            last_checkpoint = checkpoint_files[-1]
            ckpt_path = os.path.join(model_path, last_checkpoint)
            print(f"Resuming from checkpoint: {ckpt_path}")
            state = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(state)
            if "epoch_" in last_checkpoint:
                start_epoch = (
                    int(last_checkpoint.replace("epoch_", "").replace(".pth", "")) + 1
                )

    for epoch in range(start_epoch, epochs):
        time_spend = time.time()
        # ===== 训练 =====
        model.train()
        total_loss = 0
        for imgs, labels, _ in tqdm(
            train_loader, desc=f"Train Epoch {epoch}", mininterval=5
        ):
            imgs = imgs.to(device)
            labels = labels.to(device).float().unsqueeze(1)  # (B,1)

            preds = model(imgs)  # (B,1)

            loss = criterion(preds, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_train_loss = total_loss / len(train_loader)

        # ===== 验证 =====
        model.eval()
        val_loss_total = 0
        with torch.no_grad():
            for imgs, labels, _ in tqdm(
                val_loader, desc=f"Val Epoch {epoch}", mininterval=5
            ):
                imgs = imgs.to(device)
                labels = labels.to(device).float().unsqueeze(1)

                preds = model(imgs)

                loss = criterion(preds, labels)
                val_loss_total += loss.item()
        avg_val_loss = val_loss_total / len(val_loader)

        scheduler.step()

        print(
            f"Epoch {epoch}: Train Loss = {avg_train_loss:.4f}, Val Loss = {avg_val_loss:.4f}, UseTime = {time.time() - time_spend:.2f}s",
            flush=True,
        )

        # 保存每个 epoch
        torch.save(model.state_dict(), os.path.join(model_path, f"epoch_{epoch}.pth"))

        # 保存最佳模型
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), os.path.join(model_path, "best.pth"))
            counter = 0
        else:
            counter += 1

        # Early stopping
        if counter >= patience:
            print(f"Early stopping at epoch {epoch}, the model_path is {model_path}\n")
            break


if __name__ == "__main__":
    train()
