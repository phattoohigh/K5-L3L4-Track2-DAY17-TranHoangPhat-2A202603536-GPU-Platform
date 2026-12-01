from __future__ import annotations
import numpy as np, torch, torch.nn.functional as F, torchvision
from lab.common import DATA

IMAGE_SIZE, BATCH_SIZE, INFER_BATCH, NUM_WORKERS = 64, 64, 128, 2
MEAN, STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)

class ParcelImages(torch.utils.data.Dataset):
    def __init__(self, split: str):
        d = np.load(DATA / "cifar10k.npz")
        self.x = torch.from_numpy(d[f"x_{split}"]).permute(0, 3, 1, 2).contiguous()
        self.y = torch.from_numpy(d[f"y_{split}"]).long()
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.x[i], self.y[i]

def _prep(x):
    xf = x.float().div_(255.0)
    if xf.shape[-1] != IMAGE_SIZE:
        xf = F.interpolate(xf, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False, antialias=True)
    m = torch.tensor(MEAN, device=xf.device, dtype=xf.dtype).view(1, 3, 1, 1)
    s = torch.tensor(STD, device=xf.device, dtype=xf.dtype).view(1, 3, 1, 1)
    return (xf - m) / s

def build_model(): return torchvision.models.resnet18(num_classes=10)
def make_optimizer(model): return torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
def train_loader(): return torch.utils.data.DataLoader(ParcelImages("train"), batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True)
def infer_loader(): return torch.utils.data.DataLoader(ParcelImages("test"), batch_size=INFER_BATCH, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True)

def train_one_epoch(model, opt, loader, device):
    model.train(); model.to(memory_format=torch.channels_last)
    scaler = torch.amp.GradScaler("cuda"); lt = []
    for x, y in loader:
        x = _prep(x.to(device, non_blocking=True)).to(memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss = F.cross_entropy(model(x), y)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        lt.append(loss.detach())
    return [float(t) for t in lt]

def prepare_for_inference(model, device): return model.to(device=device, dtype=torch.float16, memory_format=torch.channels_last).eval()
@torch.no_grad()
def infer_step(model, x): return model(_prep(x).to(dtype=torch.float16, memory_format=torch.channels_last))
