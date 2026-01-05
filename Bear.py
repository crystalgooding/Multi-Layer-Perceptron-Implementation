import numpy as np
import matplotlib.pyplot as plt
import torch
import sys
import cv2
import urllib.request

# download img
urllib.request.urlretrieve(
    "https://user-images.githubusercontent.com/29124670/266203829-06705829-b2a2-472d-8186-313b6322afb8.jpg",
    "bear.jpg"
)

bear_img = cv2.imread("bear.jpg", cv2.IMREAD_GRAYSCALE)

#cv2.imshow("bear", bear_img)


height, width = bear_img.shape
NUM_TRAIN = 100000
NUM_VAL = 20000
NUM_TEST = 20000
BATCH_SIZE = 128
W = width - 1
H = height - 1


#training
train_points = np.random.uniform(-1, 1, (NUM_TRAIN, 2)).astype(np.float32)
x_px = ((train_points[:,0] + 1)/2 * (width-1)).astype(int)
y_px = ((1 - (train_points[:,1] + 1)/2) * (height-1)).astype(int)
train_labels = (bear_img[y_px, x_px] > BATCH_SIZE).astype(np.float32)

#validation
val_points = np.random.uniform(-1, 1, (NUM_VAL, 2)).astype(np.float32)
x_px = ((val_points[:,0] + 1)/2 * (width-1)).astype(int)
y_px = ((1 - (val_points[:,1] + 1)/2) * (height-1)).astype(int)
val_labels = (bear_img[y_px, x_px] > BATCH_SIZE).astype(np.float32)

#testing
test_points = np.random.uniform(-1, 1, (NUM_TEST, 2)).astype(np.float32)
x_px = ((test_points[:,0] + 1)/2 * (width-1)).astype(int)
y_px = ((1 - (test_points[:,1] + 1)/2) * (height-1)).astype(int)
test_labels = (bear_img[y_px, x_px] > BATCH_SIZE).astype(np.float32)

plt.figure(figsize=(5,5))
plt.scatter(train_points[train_labels==1,0], train_points[train_labels==1,1], c='red', s=0.1)
plt.scatter(train_points[train_labels==0,0], train_points[train_labels==0,1], c='blue', s=0.1)
plt.title("Training Points (Bear Shape)")
plt.axis('square')
plt.show()


train_dataset = torch.utils.data.TensorDataset(torch.as_tensor(train_points, dtype=torch.float32),
torch.as_tensor(train_labels, dtype=torch.float32).unsqueeze(-1))
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

val_dataset = torch.utils.data.TensorDataset(torch.as_tensor(val_points, dtype=torch.float32),
torch.as_tensor(val_labels, dtype=torch.float32).unsqueeze(-1))
val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

test_dataset = torch.utils.data.TensorDataset(torch.as_tensor(test_points, dtype=torch.float32),
torch.as_tensor(test_labels, dtype=torch.float32).unsqueeze(-1))
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)


model = torch.nn.Sequential(
    torch.nn.Linear(2, 500), 
    torch.nn.ReLU(),
    torch.nn.Linear(500, 1),
    torch.nn.Sigmoid()
)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = torch.nn.BCELoss()

EPOCHS = 100
train_losses = []
val_accuracies = []

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0

    for pts, lbls in train_loader:
        optimizer.zero_grad()
        outputs = model(pts)
        loss = criterion(outputs, lbls)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_train_loss = total_loss / len(train_loader)
    train_losses.append(avg_train_loss)
    print(f"Epoch {epoch}. Training loss: {avg_train_loss}")


    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for pts, lbls in val_loader:
            outputs = model(pts)
            preds = (outputs > 0.5).float()
            correct += (preds == lbls).sum().item()
            total += lbls.size(0)
    val_acc = correct / total
    val_accuracies.append(val_acc)
    print(f'Epoch {epoch}. Validation Accuracy: {val_acc}')

model.eval()
correct = 0
total = 0
with torch.no_grad():
    for pts, lbls in test_loader:
        outputs = model(pts)
        preds = (outputs > 0.5).float()
        correct += (preds == lbls).sum().item()
        total += lbls.size(0)
test_acc = correct / total
print(f"\nFinal Test Accuracy: {test_acc:.4f}")

#plot
plt.figure(figsize=(10,5))
plt.plot(range(EPOCHS), train_losses, label="Training Loss")
plt.plot(range(EPOCHS), val_accuracies, label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Value")
plt.title("Training Loss & Validation Accuracy over Epochs")
plt.legend()
plt.grid(True)
plt.show()