import torch

def stat_loss(pred, mean, min_v, max_v, get_mean = True):
    loss = (pred - mean) ** 2
    loss += torch.relu(min_v - pred) ** 2
    loss += torch.relu(pred - max_v) ** 2
    return loss.mean()