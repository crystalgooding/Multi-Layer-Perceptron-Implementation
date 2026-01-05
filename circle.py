import numpy as np
import matplotlib.pyplot as plt
import torch


# Create datasets: points, labels
# points = your code
# labels = your code
points = np.random.uniform(-5, 5, (100_000, 2)).astype(np.float32)
labels = ((points[:, 0]**2 + points[:, 1]**2) <= 2.5**2).astype(np.float32)

# Plot the data points and their corresponding labels
plt.scatter(points[labels == 1, 0], points[labels == 1, 1], c='red', s=0.1)
plt.scatter(points[labels == 0, 0], points[labels == 0, 1], c='blue', s=0.1)
plt.axis('square')
plt.show()

print(points.shape, labels.shape)

train_dataset = torch.utils.data.TensorDataset(torch.as_tensor(points, dtype=torch.float32), torch.as_tensor(labels, dtype=torch.float32).unsqueeze(-1))
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
# create validation set
# points, labels
val_dataset = torch.utils.data.TensorDataset(torch.as_tensor(points, dtype=torch.float32), torch.as_tensor(labels, dtype=torch.float32).unsqueeze(-1))
val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=64, shuffle=False)

test_points = np.random.uniform(-5, 5, (20_000, 2)).astype(np.float32)
test_labels = ((test_points[:, 0]**2 + test_points[:, 1]**2) <= 2.5**2).astype(np.float32)



model = torch.nn.Sequential(
    # using torch.nn.Linear for linear layer
    # using torch.nn.ReLU for activation function
    # using torch.nn.Sigmoid or torch.nn.softmax as the last layer as it is binary classification
    torch.nn.Linear(2, 50),
    torch.nn.ReLU(),
    torch.nn.Linear(50, 1),
    torch.nn.Sigmoid()
)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001) # optimizer
criterion = torch.nn.BCELoss() # divergence function


epochs = 20
train_losses = []
val_accuracies = []

# training process starts

for epoch in range(epochs):
    total_loss = 0.0
    plt.clf()

    for pts, lbls in train_loader:
        logits = model(pts)
        loss = criterion(logits, lbls)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    train_losses.append(avg_loss)
    print(f"Epoch {epoch}. Training loss: {avg_loss}")

    model.eval()
    total_val_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for pts, lbls in val_loader:
            logits = model(pts)

            # loss
            val_loss = criterion(logits, lbls)
            total_val_loss += val_loss.item()

            # accuracy
            preds = (logits > 0.5).float()
            correct += (preds == lbls).sum().item()
            total += lbls.size(0)
    val_acc = correct / total
    val_accuracies.append(val_acc)
    print(f'Epoch {epoch}. Validation Accuracy: {val_acc}')
    

model.eval()

test_points_t = torch.as_tensor(test_points, dtype=torch.float32)
test_labels_t = torch.as_tensor(test_labels, dtype=torch.float32).unsqueeze(-1)

with torch.no_grad():
    outputs = model(test_points_t)
    preds = (outputs > 0.5).float()
    test_accuracy = (preds == test_labels_t).float().mean().item()

print(f"\nFinal Test Accuracy: {test_accuracy:.4f}")

#plot
plt.figure(figsize=(10,5))
plt.plot(range(epochs), train_losses, label="Training Loss")
plt.plot(range(epochs), val_accuracies, label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Value")
plt.title("Training Loss & Validation Accuracy Over Epochs")
plt.legend()
plt.grid(True)

plt.show()