import torch
import torch.nn as nn
from torch.ao.nn.quantized.functional import threshold
from torch.utils.data import DataLoader, TensorDataset, random_split, WeightedRandomSampler
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


class SimpleFeedforward(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(SimpleFeedforward, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(hidden_size, hidden_size),
            nn.Dropout(p=0.2),
            nn.Linear(hidden_size, hidden_size),
            nn.Dropout(p=0.2),
            nn.Linear(hidden_size, 2)

        )
        self.decoder = nn.Sequential(
            nn.Linear(2, hidden_size),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(hidden_size, hidden_size),
            nn.Dropout(p=0.2),
            nn.Linear(hidden_size, hidden_size),
            nn.Dropout(p=0.2),
            nn.ReLU(),
            nn.Linear(hidden_size, input_size)
        )

        self.predictor = nn.Sequential(
            nn.Linear(2, hidden_size),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(hidden_size, 1),
            nn.Sigmoid(),
        )

        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize weights using Xavier/Glorot initialization"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                # Xavier initialization for weights
                nn.init.xavier_uniform_(module.weight)
                # Initialize biases to zero
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, x):

        z = self.encoder(x)
        x_hat = self.decoder(z)
        prediction = self.predictor(z)
        return z, x_hat, prediction

    def evaluate(self, x):
        with torch.no_grad():
            return self.forward(x)

df = pd.read_csv("../test_data.csv")
df['improvement'] = 100 * (df['algo_solver_obj'] - df['algo_heuristic_obj'])/df['algo_solver_obj']
df['improvement'] = (df['improvement'] - df['improvement'].min()) / (df['improvement'].max() - df['improvement'].min())


bb_solv = df.improvement[df.improvement > 0]
bb_ga = df.improvement[df.improvement < 0]

# y = df[df.columns[31:33]].to_numpy()
y = df.improvement.to_numpy()

X = df[df.columns[2:31]].to_numpy()
for i in range(X.shape[1]):
    X[:, i] = (X[:, i] - np.min(X[:, i])) / (np.max(X[:, i]) - np.min(X[:, i]))

X_tensor = torch.FloatTensor(X)
Y_tensor = torch.FloatTensor(y).unsqueeze(1)

# Create dataloader
dataset = TensorDataset(X_tensor, Y_tensor)

# Split into train (80%) and test (20%)
train_size = int(0.5 * len(dataset))
test_size = len(dataset) - train_size
train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

# Create dataloaders
# train_dataloader = DataLoader(train_dataset, batch_size=64, shuffle=True)
# test_dataloader = DataLoader(test_dataset, batch_size=64, shuffle=False)


train_indices = train_dataset.indices
train_labels = y[train_indices].round().astype(int)  # Only training labels

# Calculate class weights using ONLY training labels
class_counts = np.bincount(train_labels)
class_weights = 1.0 / class_counts
sample_weights = class_weights[train_labels]

# Create sampler for training only
train_sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)

# Create dataloaders
train_dataloader = DataLoader(
    train_dataset,
    batch_size=128,
    sampler=train_sampler  # Balanced batches
)



test_indices = test_dataset.indices
test_labels = y[test_indices].round().astype(int)  # Only testing labels

# Calculate class weights using ONLY testing labels
class_counts = np.bincount(test_labels)
class_weights = 1.0 / class_counts
sample_weights = class_weights[test_labels]

# Create sampler for testing only
test_sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)

test_dataloader = DataLoader(
    test_dataset,
    batch_size=128,
    sampler=test_sampler  # No sampler for test
)



print(f"Total samples: {len(dataset)}")
print(f"Training samples: {len(train_dataset)}")
print(f"Test samples: {len(test_dataset)}")


def loss_fun(prediction, target, x, x_batch, alpha=10):
    # return alpha * torch.mean((torch.abs(target - 0.5) + 0.1 * (target - 0.5)/torch.abs(target - 0.5)) * (prediction - target)**2) + torch.mean(x - x_batch)**2
    loss = nn.BCELoss()
    return loss(prediction, target)



# Example training loop structure
def train_model(model, train_loader, test_loader, alpha, epochs=100):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # Initialize checkpoint variables (memory only)
    best_test_error = float('inf')
    best_model_state = None

    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0
        for batch_X, batch_Y in train_loader:
            optimizer.zero_grad()
            z, x_hat, prediction = model(batch_X)
            loss = loss_fun(prediction, batch_Y, x_hat, batch_X, alpha=alpha)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # Evaluation phase
        model.eval()
        test_loss = 0
        errors = []
        with torch.no_grad():
            for batch_X, batch_Y in test_loader:
                z, x_hat, prediction = model(batch_X)
                loss = criterion(prediction, batch_Y)
                errors.append((torch.round(prediction) - torch.round(batch_Y)).abs().mean().item())
                test_loss += loss.item()

        current_test_error = np.mean(errors)

        # Save best model in memory (no disk write)
        if current_test_error < best_test_error:
            best_test_error = current_test_error
            best_model_state = model.state_dict().copy()  # Deep copy to memory
            print(f"*** New best model at epoch {epoch + 1} with test error: {best_test_error:.4f} ***")

        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch + 1}/{epochs} - Train Loss: {train_loss / len(train_loader):.4f}, "
                f"Test Loss: {test_loss / len(test_loader):.4f}    Error: {current_test_error:.4f}")

    # Load the best model from memory
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"\nTraining complete. Loaded best model from epoch with test error: {best_test_error:.4f}")

    return model

input_size = X_tensor.shape[1]  # 29 features (columns 2:31)
hidden_size = 128  # You can adjust this
ALPHA = 1000
model = SimpleFeedforward(input_size, hidden_size)

model = train_model(model, train_dataloader, test_dataloader, alpha=ALPHA, epochs=1000)

z, x_hat, prediction = model(X_tensor)

z = z.cpu().detach().numpy()
y_ = Y_tensor.cpu().detach().numpy()

threshold = 0.05
colors = ['b' if el <= 0.5 - threshold else ('k' if 0.5 - threshold < el <= 0.5 + threshold else 'r')  for el in y_]

colors_quadratic = (y_ - 0.5) ** 2
colors_quadratic = (colors_quadratic - colors_quadratic.min()) / (colors_quadratic.max() - colors_quadratic.min())

plt.scatter(z[:, 0], z[:, 1], marker="o", c=colors, s=2)
plt.show()

plt.scatter(z[:, 0], z[:, 1], marker="o", c=y_, s=4, cmap='autumn')
plt.show()

np.unique_counts(colors)

x_ga = X_tensor[torch.where(Y_tensor > 0.5)[0]]
_, _, res = model(x_ga)
print(torch.round(res).sum() / res.shape[0])

x_exact = X_tensor[torch.where(Y_tensor < 0.5)[0]]
_, _, res = model(x_exact)
print((1 - torch.round(res)).sum()/res.shape[0])

res.shape[0]
