#!/usr/bin/env python3
"""
EEGNet (PyTorch) on EEGBCI (Left vs Right)
------------------------------------------
- Downloads subject 1, runs 3 & 7 (motor imagery)
- Band-pass 8–30 Hz, resample 128 Hz
- Epochs on T1/T2 cues (left/right), window 0–4s
- Train/val split, train EEGNet, print accuracy

Dependencies:
  pip install mne numpy scipy scikit-learn torch

Run:
  python mne_eegbci_eegnet_supervised.py --subject 1 --runs 3 7 --epochs 30 --batch_size 64
"""
import argparse
import numpy as np
import mne
from mne.datasets import eegbci
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

# ---------------- MNE: load + epoch (same logic as CSP script) ----------------
def load_eegbci_subject(subject:int=1, runs=None, l_freq=8., h_freq=30., resample=128):
    if runs is None:
        runs = [3,7]
    files = eegbci.load_data(subject, runs)
    raws = [mne.io.read_raw_edf(f, preload=True, verbose=False) for f in files]
    raw = mne.concatenate_raws(raws)
    raw.set_montage("standard_1020", on_missing="ignore")
    raw.filter(l_freq=l_freq, h_freq=h_freq, fir_design="firwin")
    if resample:
        raw.resample(resample)
    events, event_id = mne.events_from_annotations(raw)
    wanted = {k:v for k,v in event_id.items() if k in ("T1","T2")}
    if not wanted:
        wanted = {}
        for k,v in event_id.items():
            if "T1" in k: wanted["T1"] = v
            if "T2" in k: wanted["T2"] = v
    if set(wanted.keys()) != {"T1","T2"}:
        raise RuntimeError(f"Could not find T1/T2 in event_id. Found keys: {list(event_id.keys())}")
    return raw, events, wanted

def epochs_Xy(raw, events, event_id, tmin=0.0, tmax=4.0, baseline=None):
    picks = mne.pick_types(raw.info, meg=False, eeg=True, eog=False, stim=False)
    epochs = mne.Epochs(raw, events, event_id=event_id, tmin=tmin, tmax=tmax,
                        baseline=baseline, picks=picks, preload=True, reject=None)
    X = epochs.get_data()  # (N, C, T)
    y = epochs.events[:, 2]
    class_vals = [event_id["T1"], event_id["T2"]]
    y = np.array([0 if lab==class_vals[0] else 1 for lab in y])
    return X, y, picks

# ---------------- Minimal EEGNet (Lawhern et al., 2018 style, simplified) ----------------
class EEGNet(nn.Module):
    def __init__(self, n_channels, n_samples, n_classes=2, 
                 F1=8, D=2, F2=16, kernel_length=64, pool_size=4, dropout=0.5):
        super().__init__()
        self.n_channels = n_channels
        self.n_samples = n_samples
        # Input: (B, 1, C, T)
        self.firstconv = nn.Sequential(
            nn.Conv2d(1, F1, (1, kernel_length), padding=(0, kernel_length//2), bias=False),
            nn.BatchNorm2d(F1)
        )
        # Depthwise conv across channels
        self.depthwise = nn.Sequential(
            nn.Conv2d(F1, F1*D, (n_channels, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1*D),
            nn.ELU(),
            nn.AvgPool2d((1, pool_size)),
            nn.Dropout(dropout)
        )
        # Separable conv (depthwise temporal + pointwise)
        self.separable = nn.Sequential(
            nn.Conv2d(F1*D, F1*D, (1, 16), padding=(0, 8), groups=F1*D, bias=False),
            nn.Conv2d(F1*D, F2, (1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, pool_size)),
            nn.Dropout(dropout)
        )
        # Compute flattened dim
        with torch.no_grad():
            x = torch.zeros(1, 1, n_channels, n_samples)
            x = self.firstconv(x)
            x = self.depthwise(x)
            x = self.separable(x)
            flat_dim = x.numel()
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, n_classes)
        )
    def forward(self, x):
        # x: (B, C, T) -> (B, 1, C, T)
        x = x.unsqueeze(1)
        x = self.firstconv(x)
        x = self.depthwise(x)
        x = self.separable(x)
        x = self.classifier(x)
        return x

# ---------------- Train/Eval helpers ----------------
def train_one_epoch(model, loader, optim, loss_fn, device):
    model.train()
    total, correct, loss_sum = 0, 0, 0.0
    for Xb, yb in loader:
        Xb, yb = Xb.to(device), yb.to(device)
        optim.zero_grad()
        logits = model(Xb)
        loss = loss_fn(logits, yb)
        loss.backward()
        optim.step()
        loss_sum += loss.item() * Xb.size(0)
        preds = logits.argmax(1)
        correct += (preds == yb).sum().item()
        total += Xb.size(0)
    return loss_sum/total, correct/total

@torch.no_grad()
def eval_epoch(model, loader, loss_fn, device):
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    for Xb, yb in loader:
        Xb, yb = Xb.to(device), yb.to(device)
        logits = model(Xb)
        loss = loss_fn(logits, yb)
        loss_sum += loss.item() * Xb.size(0)
        preds = logits.argmax(1)
        correct += (preds == yb).sum().item()
        total += Xb.size(0)
    return loss_sum/total, correct/total

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", type=int, default=1)
    parser.add_argument("--runs", type=int, nargs="+", default=[3,7])
    parser.add_argument("--tmin", type=float, default=0.0)
    parser.add_argument("--tmax", type=float, default=4.0)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.5)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw, events, event_id = load_eegbci_subject(args.subject, args.runs)
    X, y, picks = epochs_Xy(raw, events, event_id, tmin=args.tmin, tmax=args.tmax)

    print("X:", X.shape)  # (N, C, T)
    import numpy as np
    print("y counts:", dict(zip(*np.unique(y, return_counts=True))))
    print("event_id:", event_id)

    # shapes
    N, C, T = X.shape
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
    )

    # to torch tensors (float32 for X, long for y)
    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.long)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.long)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=args.batch_size, shuffle=False)

    model = EEGNet(n_channels=C, n_samples=T, n_classes=2, dropout=args.dropout).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optim = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_acc = 0.0
    for ep in range(1, args.epochs+1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optim, loss_fn, device)
        te_loss, te_acc = eval_epoch(model, test_loader, loss_fn, device)
        if te_acc > best_acc:
            best_acc = te_acc
        print(f"Epoch {ep:02d} | train loss {tr_loss:.4f} acc {tr_acc:.3f} | test loss {te_loss:.4f} acc {te_acc:.3f}")

    print(f"\nSubject {args.subject}, runs {args.runs} → epochs: {N}, channels: {C}, samples: {T}")
    print(f"Best Test Accuracy: {best_acc:.3f}")

if __name__ == "__main__":
    main()