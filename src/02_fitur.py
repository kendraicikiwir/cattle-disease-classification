"""Ambil fitur tiap foto dengan ResNet50 bawaan ImageNet, untuk mencari foto sapi yang sama."""
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

alat = "cuda" if torch.cuda.is_available() else "cpu"
ubah = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
model = models.resnet50()
model.load_state_dict(torch.load("models/awal/resnet50-11ad3fa6.pth", weights_only=True))
model.fc = nn.Identity()
model.to(alat).eval()

file = pd.read_csv("data/daftar_foto.csv").file.tolist()
fitur = []
with torch.no_grad():
    for i in range(0, len(file), 32):
        x = torch.stack([ubah(Image.open(f)) for f in file[i:i + 32]]).to(alat)
        fitur.append(nn.functional.normalize(model(x), dim=1).cpu().numpy())
np.save("data/fitur.npy", np.concatenate(fitur))
print("Fitur tersimpan:", len(file), "foto")
