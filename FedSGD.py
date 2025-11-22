# fedsgd_mnist_fixed.py
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm import tqdm
import copy


# ==================== مدل درست (با دو pooling) ====================
class MNIST_CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1, padding=1)  # 28->28
        self.conv2 = nn.Conv2d(32, 64, 3, 1, padding=1) # 14->14
        self.fc1 = nn.Linear(64 * 7 * 7, 128)           # بعد از دو pool(2): 28->14->7
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))    # 28x28
        x = F.max_pool2d(x, 2)       # 14x14
        x = F.relu(self.conv2(x))    # 14x14
        x = F.max_pool2d(x, 2)       # 7x7
        x = x.view(x.size(0), -1)    # 64*7*7 = 3136
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# ==================== کلاینت: فقط یک بچ گرادیان می‌فرسته ====================
class Client:
    def __init__(self, client_id, train_loader, device):
        self.client_id = client_id
        self.train_loader = train_loader
        self.device = device

    def compute_gradient(self, global_model):
        model = copy.deepcopy(global_model).to(self.device)
        model.train()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)  # فقط برای backward
        optimizer.zero_grad()

        data, target = next(iter(self.train_loader))
        data, target = data.to(self.device), target.to(self.device)
        output = model(data)
        loss = F.cross_entropy(output, target)
        loss.backward()

        # برگرداندن گرادیان‌های خام
        grads = []
        for p in model.parameters():
            if p.grad is not None:
                grads.append(p.grad.detach().clone())
            else:
                grads.append(torch.zeros_like(p))
        return grads


# ==================== سرور ====================
class Server:
    def __init__(self, global_model, train_loaders, test_loader, device, config):
        self.global_model = global_model.to(device)
        self.train_loaders = train_loaders
        self.test_loader = test_loader
        self.device = device
        self.config = config
        self.clients = [Client(i, loader, device) for i, loader in enumerate(train_loaders)]

    def fedavg_gradients(self, client_grads):
        avg_grad = []
        for grads in zip(*client_grads):
            avg_grad.append(torch.stack(grads, dim=0).mean(dim=0))
        return avg_grad

    def apply_gradients(self, avg_grad, lr=0.01):
        with torch.no_grad():
            idx = 0
            for p in self.global_model.parameters():
                if p.grad is not None:
                    p.grad.zero_()
                p.sub_(lr * avg_grad[idx])  # w = w - lr * avg_grad
                idx += 1

    def select_clients(self):
        import random
        num = max(1, int(self.config.frac * len(self.clients)))
        return random.sample(self.clients, num)

    def evaluate(self):
        self.global_model.eval()
        correct = total = 0
        with torch.no_grad():
            for data, target in self.test_loader:
                data, target = data.to(self.device), target.to(self.device)
                pred = self.global_model(data).argmax(dim=1)
                correct += pred.eq(target).sum().item()
                total += target.size(0)
        return 100. * correct / total

    def run(self):
        for round in range(1, self.config.num_rounds + 1):
            selected_clients = self.select_clients()
            client_grads = []

            for client in selected_clients:
                grads = client.compute_gradient(self.global_model)
                client_grads.append(grads)

            avg_grad = self.fedavg_gradients(client_grads)
            self.apply_gradients(avg_grad, lr=self.config.lr)

            if round % 10 == 0 or round <= 10:
                acc = self.evaluate()
                print(f"Round {round:3d} | Test Acc: {acc:.2f}%")

        final_acc = self.evaluate()
        print(f"\nFinal Test Accuracy: {final_acc:.2f}%")


# ==================== دیتاست ====================
def load_data(config):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_ds = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_ds = datasets.MNIST('./data', train=False, transform=transform)

    per_client = len(train_ds) // config.num_clients
    loaders = []
    indices = torch.arange(len(train_ds))
    for i in range(config.num_clients):
        start = i * per_client
        end = start + per_client if i < config.num_clients - 1 else len(train_ds)
        subset = Subset(train_ds, indices[start:end])
        loader = DataLoader(subset, batch_size=config.batch_size, shuffle=True)
        loaders.append(loader)

    test_loader = DataLoader(test_ds, batch_size=1000, shuffle=False)
    return loaders, test_loader


# ==================== تنظیمات ====================
class Config:
    num_clients = 100
    num_rounds = 200
    frac = 0.1          # 10 clients per round
    lr = 0.01
    batch_size = 64

if __name__ == "__main__":
    config = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loaders, test_loader = load_data(config)
    global_model = MNIST_CNN()

    server = Server(global_model, train_loaders, test_loader, device, config)
    server.run()

    os.makedirs("models", exist_ok=True)
    torch.save(global_model.state_dict(), "models/fedsgd_mnist_final.pth")
    print("مدل نهایی ذخیره شد: models/fedsgd_mnist_final.pth")