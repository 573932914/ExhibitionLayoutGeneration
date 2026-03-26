import os
import torch
from torch.utils.data import DataLoader, random_split
from torch import nn, optim
from datasets.hallfloorplan_wall_dataset import WallDataset
from models.wall_transformer import WallRelationTransformer


def train():
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        raise Exception("No GPU found")

    dataset = WallDataset("data/preprocessed")

    # 90% train, 10% val
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_set, val_set = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=8, shuffle=False)

    model = WallRelationTransformer().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    # BCE loss for scores (0-1), MSE for edge strength
    criterion_score = nn.BCELoss()
    criterion_edge = nn.MSELoss()

    model_path = "checkpoints/wall_transformer/"
    os.makedirs(model_path, exist_ok=True)
    best_val_loss = float("inf")

    epochs = 50
    for epoch in range(epochs):
        model.train()
        train_loss_total = 0
        for mask, labels, edges, scores in train_loader:
            mask = mask.to(device)
            labels = labels.to(device)
            edges = edges.to(device)
            scores = scores.to(device)

            edge_pred, score_pred = model(mask, labels)

            loss_edge = criterion_edge(edge_pred, edges)
            loss_score = criterion_score(score_pred, scores)
            loss = loss_edge + loss_score

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss_total += loss.item()

        # validation
        model.eval()
        val_loss_total = 0
        with torch.no_grad():
            for mask, labels, edges, scores in val_loader:
                mask = mask.to(device)
                labels = labels.to(device)
                edges = edges.to(device)
                scores = scores.to(device)

                edge_pred, score_pred = model(mask, labels)
                loss_edge = criterion_edge(edge_pred, edges)
                loss_score = criterion_score(score_pred, scores)
                val_loss_total += (loss_edge + loss_score).item()

        avg_train_loss = train_loss_total / len(train_loader)
        avg_val_loss = val_loss_total / len(val_loader)
        print(f"Epoch {epoch}: Train={avg_train_loss:.4f}, Val={avg_val_loss:.4f}")

        scheduler.step()

        torch.save(model.state_dict(), os.path.join(model_path, f"epoch_{epoch}.pth"))
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), os.path.join(model_path, "best.pth"))


if __name__ == "__main__":
    train()
