# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Riccardo Genco
# E9 rounds C7-C8: DINOv2-small codes of the views (CPU)
# Da eseguire sul PC (CPU): codifiche DINOv2-small delle viste di viste.npz, a 112 px (8x8 patch).
import numpy as np, torch
from PIL import Image
from transformers import AutoModel
torch.set_num_threads(8)
d = np.load("viste.npz")
img = d["img"]
m = AutoModel.from_pretrained("facebook/dinov2-small").eval()
mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
cls, med = [], []
with torch.no_grad():
    for i in range(0, len(img), 64):
        b = np.stack([np.asarray(Image.fromarray(x).resize((112, 112), Image.NEAREST)) for x in img[i:i + 64]])
        t = (torch.tensor(b).permute(0, 3, 1, 2).float() / 255 - mean) / std
        h = m(pixel_values=t).last_hidden_state
        cls.append(h[:, 0].numpy()); med.append(h[:, 1:].mean(1).numpy())
np.savez_compressed("dino_viste.npz", chiavi=d["chiavi"], cls=np.concatenate(cls), media=np.concatenate(med))
print("ok", len(img))
