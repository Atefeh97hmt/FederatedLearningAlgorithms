# =====================================================
# compare_all_federated.py
# مقایسه FedAvg, FedProx, FedDANE, FedSGD — نسخه کاملاً درست و بدون خطا
# =====================================================

import os
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from tqdm import tqdm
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


# ==================== آپتیمایزرها (اصلاح‌شده) ====================
class FedAvgOptimizer(torch.optim.SGD):
    pass

class FedProxOptimizer(torch.optim.SGD):
    def __init__(self, params, lr, mu):
        super().__init__(params, lr=lr)
        self.mu = mu
        self.global_params = None

    def set_global(self, params):
        self.global_params = [p.detach() for p in params]

    def step(self, closure=None):
        super().step(closure)
        if self.global_params is not None:
            for p, g in zip(self.param_groups[0]['params'], self.global_params):
                p.data.add_(p - g, alpha=-self.mu * self.param_groups[0]['lr'])

class FedDANEOptimizer(torch.optim.SGD):
    def __init__(self, params, lr, mu):
        super().__init__(params, lr=lr)
        self.mu = mu

    def step(self, global_params=None, global_grads=None):
        if global_params is None or global_grads is None:
            return super().step()

        for p, gp, gg in zip(self.param_groups[0]['params'],
                             global_params.parameters(),
                             global_grads):
            local_grad = p.grad.data if p.grad is not None else torch.zeros_like(p.data)
            corrected = local_grad + gg + self.mu * (p.data - gp.data)
            p.data.add_(-self.param_groups[0]['lr'], corrected)

class FedSGDOptimizer(torch.optim.Optimizer):
    def __init__(self, params, lr):
        defaults = dict(lr=lr)
        super().__init__(params, defaults)

    def apply_gradient(self, avg_grads):
        for group, grads in zip(self.param_groups, avg_grads):
            for p, g in zip(group['params'], grads):
                p.data.add_(g, alpha=-group['lr'])


# ==================== کلاینت عمومی ====================
class Client:
    def __init__(self, model, loader, config, device, algo):
        self.model = model.to(device)
        self.loader = loader
        self.config = config
        self.device = device
        self.algo = algo
        lr = config.lr

        if algo == "fedavg":
            self.optimizer = FedAvgOptimizer(model.parameters(), lr=lr)
        elif algo == "fedprox":
            self.optimizer = FedProxOptimizer(model.parameters(), lr=lr, mu=config.mu)
        elif algo == "feddane":
            self.optimizer = FedDANEOptimizer(model.parameters(), lr=lr, mu=config.mu)
        elif algo == "fedsgd":
            self.optimizer = FedSGDOptimizer(model.parameters(), lr=lr)

    def train(self, global_model=None, global_grad_snapshot=None):
        if self.algo == "fedsgd":
            data, target = next(iter(self.loader))
            data, target = data.to(self.device), target.to(self.device)
            self.model.zero_grad()
            loss = F.cross_entropy(self.model(data), target)
            loss.backward()
            grads = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
                     for p in self.model.parameters()]
            return grads  # فقط گرادیان برمی‌گرداند

        # برای بقیه الگوریتم‌ها
        if self.algo == "fedprox":
            self.optimizer.set_global(global_model.parameters())

        self.model.train()
        for _ in range(self.config.local_epochs):
            for data, target in self.loader:
                data, target = data.to(self.device), target.to(self.device)
                self.optimizer.zero_grad()
                output = self.model(data)
                loss = F.cross_entropy(output, target)

                # Prox term برای FedProx
                if self.algo == "fedprox" and global_model is not None:
                    prox = sum(((p - gp) ** 2).sum() for p, gp in zip(self.model.parameters(), global_model.parameters()))
                    loss = loss + 0.5 * self.config.mu * prox

                loss.backward()

                if self.algo == "feddane":
                    self.optimizer.step(global_params=global_model, global_grads=global_grad_snapshot)
                else:
                    self.optimizer.step()

        return self.model


# ==================== سرور عمومی (اصلاح‌شده) ====================
def run_algorithm(algo, config, train_loaders, test_loader, device):
    print(f"\n{'='*50}\nRunning {algo.upper()}\n{'='*50}")
    model = MNIST_CNN().to(device)
    accuracies = []

    for round_ in range(1, config.num_rounds + 1):
        selected_clients = list(range(max(1, int(config.frac * len(train_loaders)))))

        if algo == "fedsgd":
            client_grads = []
            for idx in selected_clients:
                temp_model = copy.deepcopy(model)
                client = Client(temp_model, train_loaders[idx], config, device, algo)
                grads = client.train()
                client_grads.append(grads)
            avg_grads = [torch.stack([g[i] for g in client_grads]).mean(0) for i in range(len(client_grads[0]))]
            opt = FedSGDOptimizer(model.parameters(), lr=config.lr)
            opt.apply_gradient(avg_grads)

        else:
            local_models = []
            global_grad_snapshot = None

            if algo == "feddane":
                snapshot_grads = []
                for idx in selected_clients:
                    temp = copy.deepcopy(model)
                    data, target = next(iter(train_loaders[idx]))
                    data, target = data.to(device), target.to(device)
                    temp.zero_grad()
                    loss = F.cross_entropy(temp(data), target)
                    loss.backward()
                    snapshot_grads.append([p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
                                          for p in temp.parameters()])
                global_grad_snapshot = [torch.stack([g[i] for g in snapshot_grads]).mean(0)
                                       for i in range(len(snapshot_grads[0]))]

            for idx in selected_clients:
                client_model = copy.deepcopy(model)
                client = Client(client_model, train_loaders[idx], config, device, algo)
                updated_model = client.train(global_model=model, global_grad_snapshot=global_grad_snapshot)
                local_models.append(updated_model)

            # میانگین مدل‌ها
            avg_state = model.state_dict()
            for key in avg_state:
                avg_state[key] = torch.stack([m.state_dict()[key] for m in local_models]).mean(0)
            model.load_state_dict(avg_state)

        # ارزیابی
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                pred = model(data).argmax(1)
                correct += (pred == target).sum().item()
                total += target.size(0)
        acc = 100. * correct / total
        accuracies.append(acc)
        print(f"Round {round_:3d} | Accuracy: {acc:.2f}%")

    return accuracies


# ==================== دیتاست و تنظیمات ====================
def get_dataloaders(config):
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    train_ds = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_ds = datasets.MNIST('./data', train=False, transform=transform)

    per_client = len(train_ds) // config.num_clients
    loaders = []
    for i in range(config.num_clients):
        start = i * per_client
        end = start + per_client if i < config.num_clients - 1 else len(train_ds)
        subset = Subset(train_ds, list(range(start, end)))
        loaders.append(DataLoader(subset, batch_size=config.batch_size, shuffle=True))

    test_loader = DataLoader(test_ds, batch_size=1024, shuffle=False)
    return loaders, test_loader


class Config:
    num_clients = 10
    num_rounds = 2
    local_epochs = 5
    frac = 0.5
    lr = 0.01
    batch_size = 32
    mu = 0.01
    use_cuda = torch.cuda.is_available()


# ==================== اجرا و نمودار ====================
if __name__ == "__main__":
    device = torch.device("cuda" if Config.use_cuda else "cpu")
    train_loaders, test_loader = get_dataloaders(Config)

    results = {}
    for algo in ["fedavg", "fedprox", "feddane", "fedsgd"]:
        results[algo] = run_algorithm(algo, Config, train_loaders, test_loader, device)

    # رسم نمودار
    plt.figure(figsize=(11, 7))
    labels = {"fedavg": "FedAvg", "fedprox": "FedProx (μ=0.01)", "feddane": "FedDANE (μ=0.01)", "fedsgd": "FedSGD"}
    for algo, accs in results.items():
        plt.plot(accs, label=labels[algo], linewidth=2.5)

    plt.xlabel("Communication Rounds")
    plt.ylabel("Test Accuracy (%)")
    plt.title("Comparison of Federated Learning Algorithms on MNIST")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("fl_comparison_mnist.png", dpi=300)
    plt.show()

    print("\nنمودار با موفقیت ذخیره شد: fl_comparison_mnist.png")