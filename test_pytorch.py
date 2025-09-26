# eegnet_multi_session.py
import os, numpy as np, mne, warnings
from pathlib import Path
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# ===== 0) CONFIG =====
TRAIN_FILES = [
    "./BCICIV_2b_gdf/B0101T.gdf",
    "./BCICIV_2b_gdf/B0102T.gdf",
    "./BCICIV_2b_gdf/B0103T.gdf",
]
EVAL_FILES = [
    "./BCICIV_2b_gdf/B0104E.gdf",
    "./BCICIV_2b_gdf/B0105E.gdf",
]

USE_CPU     = True
DEVICE      = "cpu" if USE_CPU else ("cuda" if torch.cuda.is_available() else "cpu")
BP_LO, BP_HI= 4., 40.
NOTCH       = 50.
TMIN, TMAX  = 0.0, 4.0
BATCH_SIZE  = 32
EPOCHS      = 200
LR          = 5e-4          # ลด LR ให้เสถียรขึ้น
WEIGHT_DECAY= 1e-4
DROPOUT     = 0.35
PATIENCE    = 25
SEED        = 42
torch.manual_seed(SEED); np.random.seed(SEED)
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # กัน PyTorch แอบ init CUDA

# ===== 1) MODEL =====
class EEGNet(nn.Module):
    def __init__(self, chans, samples, n_classes=2, F1=8, D=2, kern_ms=250, sfreq=250.0, dropout=0.35):
        super().__init__()
        kern_len = max(3, int((kern_ms/1000.0)*sfreq))
        F2 = F1 * D
        self.conv_time = nn.Conv2d(1, F1, kernel_size=(1, kern_len), padding=(0, kern_len//2), bias=False)
        self.bn_time   = nn.BatchNorm2d(F1)
        self.conv_depth= nn.Conv2d(F1, F1*D, kernel_size=(chans, 1), groups=F1, bias=False)
        self.bn_depth  = nn.BatchNorm2d(F1*D)
        self.act1      = nn.ELU()
        self.pool1     = nn.AvgPool2d(kernel_size=(1, 8))
        self.drop1     = nn.Dropout(dropout)
        self.conv_sep_depth = nn.Conv2d(F1*D, F1*D, kernel_size=(1, 16), padding=(0, 8), groups=F1*D, bias=False)
        self.conv_sep_point = nn.Conv2d(F1*D, F2, kernel_size=(1, 1), bias=False)
        self.bn_sep    = nn.BatchNorm2d(F2)
        self.act2      = nn.ELU()
        self.pool2     = nn.AvgPool2d(kernel_size=(1, 8))
        self.drop2     = nn.Dropout(dropout)
        self.gap       = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier= nn.Linear(F2, n_classes)

    def forward(self, x):
        x = self.bn_time(self.conv_time(x))
        x = self.conv_depth(x); x = self.bn_depth(x); x = self.act1(x); x = self.pool1(x); x = self.drop1(x)
        x = self.conv_sep_depth(x); x = self.conv_sep_point(x); x = self.bn_sep(x); x = self.act2(x); x = self.pool2(x); x = self.drop2(x)
        x = self.gap(x); x = torch.flatten(x, 1)
        return self.classifier(x)

# ===== 2) IO & PREP =====
def pick_c3_cz_c4(raw):
    # รองรับชื่อแบบ 'EEG:C3' ฯลฯ
    simple = {ch: ch.split(':')[-1] for ch in raw.ch_names}
    inv = {v: k for k, v in simple.items()}
    want = ['C3','Cz','C4']
    if all(w in inv for w in want):
        picks = [raw.ch_names.index(inv[w]) for w in want]
        used  = [raw.ch_names[i] for i in picks]
        return picks, used
    # fallback 3 EEG แรก
    eeg_picks = mne.pick_types(raw.info, eeg=True, eog=False, stim=False, exclude='bads')
    assert len(eeg_picks) >= 3, "EEG channels < 3"
    picks = eeg_picks[:3]
    used = [raw.ch_names[i] for i in picks]
    return picks, used

def load_epochs_from_file(path, tmin=TMIN, tmax=TMAX, bp=(BP_LO,BP_HI), notch=NOTCH):
    assert os.path.exists(path), f"Missing file: {path}"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = mne.io.read_raw_gdf(path, preload=True, verbose=False)
    sfreq = raw.info['sfreq']
    picks, used = pick_c3_cz_c4(raw)

    # กรอง
    raw.filter(bp[0], bp[1], fir_design='firwin', verbose=False)
    if notch:
        raw.notch_filter(notch, verbose=False)

    # events (คงรหัส 769/770)
    ev_map_in = {'769': 769, '770': 770}
    events, _ = mne.events_from_annotations(raw, event_id=ev_map_in)
    mask = np.isin(events[:,2], [769,770]); events = events[mask]
    assert len(events) > 0, f"No 769/770 in {path}"

    epochs = mne.Epochs(raw, events, {'left':769, 'right':770},
                        tmin=tmin, tmax=tmax, baseline=None,
                        picks=picks, preload=True, detrend=1, verbose=False)

    X = epochs.get_data().astype(np.float32)    # (N, C, T)
    y = epochs.events[:, 2]                     # 769/770
    return X, y, sfreq, used, Path(path).name

def stack_sessions(paths):
    Xs, ys, names = [], [], []
    sfreq_ref = None
    for p in paths:
        X, y, sf, used, nm = load_epochs_from_file(p)
        if sfreq_ref is None:
            sfreq_ref = sf
        else:
            assert abs(sf - sfreq_ref) < 1e-6, f"Inconsistent sfreq: {p} {sf} vs {sfreq_ref}"
        Xs.append(X); ys.append(y); names.append(nm)
        print(f"{nm}: X={X.shape}, labels={np.bincount((y==770).astype(int))} (right count)")

    X = np.concatenate(Xs, axis=0)
    y = np.concatenate(ys, axis=0)
    le = LabelEncoder()
    y = le.fit_transform(y)          # 769->0 , 770->1
    X = np.expand_dims(X, 1)         # (N, 1, C, T)
    N, _, C, T = X.shape
    print(f"[STACK] X={X.shape}, y balance={np.bincount(y)}")
    return X, y, int(C), int(T), sfreq_ref

# ===== 3) TRAINING LOOP (with early stopping) =====
def train_model(X, y, C, T, sfreq, device=DEVICE):
    X_t = torch.from_numpy(X)
    y_t = torch.from_numpy(y)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr_idx, va_idx = next(sss.split(X, y))

    train_ds = TensorDataset(X_t[tr_idx], y_t[tr_idx])
    val_ds   = TensorDataset(X_t[va_idx], y_t[va_idx])
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_dl   = DataLoader(val_ds,   batch_size=256, shuffle=False)

    model = EEGNet(chans=C, samples=T, n_classes=2, F1=8, D=2,
                   kern_ms=250, sfreq=sfreq, dropout=DROPOUT).to(device)
    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_acc, best_state, best_ep = 0.0, None, -1
    wait = 0
    for ep in range(1, EPOCHS+1):
        # train
        model.train()
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward(); opt.step()

        # validate
        model.eval(); preds=[]; trues=[]; val_loss=0.0
        with torch.no_grad():
            for xb, yb in val_dl:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                val_loss += criterion(logits, yb).item() * yb.size(0)
                p = torch.argmax(logits, dim=1).cpu().numpy()
                preds.append(p); trues.append(yb.cpu().numpy())
        y_true = np.concatenate(trues); y_pred = np.concatenate(preds)
        acc = accuracy_score(y_true, y_pred)
        val_loss /= len(val_ds)
        cm = confusion_matrix(y_true, y_pred)
        print(f"epoch {ep:3d} | val acc={acc:.3f} | val loss={val_loss:.4f} | cm={cm.tolist()}")

        if acc > best_acc:
            best_acc, best_state, best_ep = acc, {k:v.cpu() for k,v in model.state_dict().items()}, ep
            wait = 0
        else:
            wait += 1
        if wait >= PATIENCE:
            print(f"Early stop @ep{ep} (best acc {best_acc:.3f} @ep{best_ep})")
            break

    # load best
    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"[FINAL] best val acc={best_acc:.3f} @ep{best_ep}")
    return model

# ===== 4) EVALUATION ON E-FILES =====
def eval_on_file(model, path):
    X, y_raw, sf, used, nm = load_epochs_from_file(path)
    le = LabelEncoder()
    y = le.fit_transform(y_raw)  # 769->0, 770->1
    X = np.expand_dims(X, 1)
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    dl = DataLoader(ds, batch_size=256, shuffle=False)

    model.eval(); preds=[]; trues=[]; val_loss=0.0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for xb, yb in dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            logits = model(xb)
            val_loss += criterion(logits, yb).item() * yb.size(0)
            p = torch.argmax(logits, dim=1).cpu().numpy()
            preds.append(p); trues.append(yb.cpu().numpy())
    y_true = np.concatenate(trues); y_pred = np.concatenate(preds)
    acc = accuracy_score(y_true, y_pred)
    cm  = confusion_matrix(y_true, y_pred)
    val_loss /= len(ds)
    return nm, acc, val_loss, cm, np.bincount(y_true, minlength=2)

def main():
    # stack train sessions
    X_tr, y_tr, C, T, sf = stack_sessions(TRAIN_FILES)
    # train
    model = train_model(X_tr, y_tr, C, T, sf, device=DEVICE)
    # eval per E-file
    all_true, all_pred = [], []
    accs = []
    for f in EVAL_FILES:
        nm, acc, loss, cm, counts = eval_on_file(model, f)
        accs.append(acc)
        print(f"[EVAL] {nm}: acc={acc:.3f} | loss={loss:.4f} | cm={cm.tolist()} | counts(y)={counts.tolist()}")

    print(f"[EVAL] mean acc over {len(EVAL_FILES)} files = {np.mean(accs):.3f} ± {np.std(accs):.3f}")

if __name__ == "__main__":
    main()
