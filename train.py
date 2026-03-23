import torch
import torch.nn.functional as F

def train(model, data_loader, optimizer):
    model.train()

    for x, y in data_loader:
        optimizer.zero_grad()

        logits = model(x)
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            y.view(-1)
        )

        loss.backward()
        optimizer.step()

        print("Loss:", loss.item())