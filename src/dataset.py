"""
dataset.py  —  Simulated IoT traffic dataset (N-BaIoT style)

Real N-BaIoT has 115 statistical features extracted from network traffic
of devices like Doorbells, Thermostats, Baby Monitors.
We simulate the same feature structure: 115 float features per packet window,
binary label: 0 = benign, 1 = attack (botnet traffic).

Why simulate?
  N-BaIoT download is ~1GB. For a learning demo in Codespaces we want
  instant setup. The architecture search logic is identical regardless.
  You can swap in the real dataset by replacing make_dataset() with a
  pandas read_csv of the actual N-BaIoT CSVs.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.preprocessing import StandardScaler

N_FEATURES = 115          # matches real N-BaIoT feature count
N_SAMPLES  = 12_000       # 8k train / 2k val / 2k test
ATTACK_RATIO = 0.35       # 35% attack traffic


def make_dataset(n_samples=N_SAMPLES, n_features=N_FEATURES, seed=42):
    """
    Generate synthetic N-BaIoT-style data.

    Benign traffic:  drawn from a tight multivariate normal (low variance,
                     device is doing normal things like heartbeat pings).
    Attack traffic:  drawn from a wider distribution with shifted mean
                     (botnet floods with irregular packet bursts).
    """
    rng = np.random.default_rng(seed)

    n_attack  = int(n_samples * ATTACK_RATIO)
    n_benign  = n_samples - n_attack

    # Benign: small mean, small variance — normal IoT heartbeat traffic
    benign = rng.normal(loc=0.1, scale=0.4, size=(n_benign, n_features)).astype(np.float32)

    # Attack: higher mean on first 40 features (packet rate, byte count features),
    #         large variance on rest — mimics Mirai-style flood + scan traffic
    attack_base = rng.normal(loc=0.0, scale=0.6, size=(n_attack, n_features)).astype(np.float32)
    attack_base[:, :40] += rng.normal(loc=2.5, scale=1.0, size=(n_attack, 40)).astype(np.float32)

    X = np.vstack([benign, attack_base])
    y = np.array([0] * n_benign + [1] * n_attack, dtype=np.int64)

    # Shuffle
    idx = rng.permutation(len(X))
    X, y = X[idx], y[idx]

    # Standardise (zero mean, unit variance per feature)
    scaler = StandardScaler()
    X = scaler.fit_transform(X).astype(np.float32)

    return X, y, scaler


class IoTDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def get_loaders(batch_size=256, seed=42):
    X, y, scaler = make_dataset(seed=seed)
    dataset = IoTDataset(X, y)

    n = len(dataset)
    n_train = int(0.67 * n)
    n_val   = int(0.165 * n)
    n_test  = n - n_train - n_val

    gen = torch.Generator().manual_seed(seed)
    train_ds, val_ds, test_ds = random_split(dataset, [n_train, n_val, n_test], generator=gen)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False)

    print(f"[Dataset]  Train={len(train_ds)}  Val={len(val_ds)}  Test={len(test_ds)}")
    print(f"[Dataset]  Features={N_FEATURES}  Attack ratio≈{ATTACK_RATIO:.0%}")
    return train_loader, val_loader, test_loader, N_FEATURES
