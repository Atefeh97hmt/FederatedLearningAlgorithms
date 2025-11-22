# ================================================
# fedprox_mnist.py
# یک فایل کامل و قابل اجرای فقط FedProx روی MNIST
# بدون هیچ چیز اضافه — فقط FedProx
# ================================================

import os
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import trange, tqdm
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


# ==================== مدل ====================
class MNIST_CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.fc1 = nn.Linear(12*12*64, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# ==================== آپتیمایزر FedProx ====================
class FedProxOptimizer(torch.optim.SGD):
    def __init__(self, params, lr, mu):
        super().__init__(params, lr=lr)
        self.mu = mu
        self.global_params = None

    def set_global_params(self, global_params):
        self.global_params = [p.detach() for p in global_params]

    def step(self, closure=None):
        loss = super().step(closure)
        if self.global_params is not None:
            for p, g in zip(self.param_groups[0]['params'], self.global_params):
                p.data.add_(p.data - g, alpha=-self.mu * self.param_groups[0]['lr'])
        return loss


# ==================== کلاس کلاینت (فقط برای FedProx) ====================
class Client:
    def __init__(self, model, train_loader, config, device, client_id):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.config = config
        self.device = device
        self.client_id = client_id

        lr = getattr(config, "local_lr", getattr(config, "lr", 0.01))
        self.optimizer = FedProxOptimizer(self.model.parameters(), lr=lr, mu=config.mu)

    def train(self, global_model):
        # تنظیم پارامترهای گلوبال برای proximal term
        self.optimizer.set_global_params(global_model.parameters())

        self.model.train()
        for epoch in trange(1, self.config.local_epochs + 1,
                            desc=f"Client {self.client_id} Epoch", leave=False):
            for data, target in tqdm(self.train_loader,
                                     desc=f"Client {self.client_id} Batches",
                                     leave=False, unit="batch"):
                data, target = data.to(self.device), target.to(self.device)

                self.optimizer.zero_grad()
                output = self.model(data)
                loss = F.cross_entropy(output, target)

                # اضافه کردن proximal term به loss (روش اصلی و توصیه‌شده FedProx)
                prox_term = 0.0
                for p_local, p_global in zip(self.model.parameters(), global_model.parameters()):
                    prox_term += (p_local - p_global).norm(2).pow(2)
                loss += 0.5 * self.config.mu * prox_term

                loss.backward()
                self.optimizer.step()

        return self.model


# ==================== توابع کمکی ====================
def average_models(global_model, local_models):
    if not local_models:
        return global_model
    global_dict = global_model.state_dict()
    for key in global_dict.keys():
        global_dict[key] = torch.stack([m.state_dict()[key].float() for m in local_models]).mean(0)
    global_model.load_state_dict(global_dict)
    return global_model


# ==================== سرور FedProx ====================
class Server:
    def __init__(self, config, train_loaders, test_loader, device):
        self.config = config
        self.train_loaders = train_loaders
        self.test_loader = test_loader
        self.device = device
        self.global_model = MNIST_CNN().to(self.device)

    def select_clients(self):
        num = max(1, int(self.config.frac * len(self.train_loaders)))
        return list(range(num))

    def train_clients(self, selected):
        local_models = []
        for idx in selected:
            client_model = copy.deepcopy(self.global_model)
            client = Client(client_model, self.train_loaders[idx], self.config, self.device, idx)
            local_model = client.train(global_model=self.global_model)
            local_models.append(local_model)
        return local_models

    def evaluate(self):
        self.global_model.eval()
        correct = total = 0
        with torch.no_grad():
            for data, target in self.test_loader:
                data, target = data.to(self.device), target.to(self.device)
                pred = self.global_model(data).argmax(dim=1)
                correct += (pred == target).sum().item()
                total += target.size(0)
        return 100.0 * correct / total

    def run(self):
        for r in range(1, self.config.num_rounds + 1):
            selected = self.select_clients()
            local_models = self.train_clients(selected)
            self.global_model = average_models(self.global_model, local_models)
            acc = self.evaluate()
            print(f"Round {r:3d} | Test Accuracy: {acc:.2f}%")


# ==================== دیتاست ====================
def load_mnist_partitions(config):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_ds = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_ds = datasets.MNIST('./data', train=False, download=True, transform=transform)

    per_client = len(train_ds) // config.num_clients
    loaders = []
    for i in range(config.num_clients):
        start = i * per_client
        end = start + per_client if i < config.num_clients - 1 else len(train_ds)
        subset = Subset(train_ds, list(range(start, end)))
        loader = DataLoader(subset, batch_size=config.batch_size, shuffle=True)
        loaders.append(loader)

    test_loader = DataLoader(test_ds, batch_size=config.batch_size, shuffle=False)
    return loaders, test_loader


# ==================== تنظیمات FedProx ====================
class FLConfig:
    def __init__(self):
        self.num_clients = 10
        self.num_rounds = 20
        self.local_epochs = 5
        self.frac = 0.5
        self.local_lr = 0.01
        self.lr = self.local_lr
        self.batch_size = 32
        self.use_cuda = True
        self.mu = 0.01          # مهم: مقدار mu برای FedProx


# ==================== اجرای اصلی ====================
if __name__ == "__main__":
    config = FLConfig()
    device = torch.device("cuda" if (config.use_cuda and torch.cuda.is_available()) else "cpu")

    print("در حال لود دیتاست MNIST...")
    train_loaders, test_loader = load_mnist_partitions(config)

    server = Server(config, train_loaders, test_loader, device)
    server.run()

    os.makedirs("models", exist_ok=True)
    torch.save(server.global_model.state_dict(), "models/global_fedprox.pth")
    print("مدل نهایی FedProx ذخیره شد: models/global_fedprox.pth")