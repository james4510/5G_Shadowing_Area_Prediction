import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import timm
import matplotlib.pyplot as plt
from tqdm import tqdm
import os

# ==========================================
DATASET_PATH = '5g_dataset_final.npy'
BATCH_SIZE = 16
EPOCHS = 20 
LR = 1e-4
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
# ==========================================

# 1. 데이터셋
class CoverageDataset(Dataset):
    def __init__(self, npy_file):
        self.data = np.load(npy_file, allow_pickle=True)
    def __len__(self): return len(self.data)
    def __getitem__(self, idx):
        item = self.data[idx]
        input_tensor = np.stack([item['floorplan'], item['bs_map'], item['floorplan']], axis=0)
        label_tensor = item['label'][np.newaxis, :, :]
        return torch.tensor(input_tensor, dtype=torch.float32), torch.tensor(label_tensor, dtype=torch.float32)
 
# 2. 모델 1: ViT 
class ViTCoverageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = timm.create_model('vit_tiny_patch16_224', pretrained=True)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(192, 128, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 4, 2, 1)
        )
    def forward(self, x):
        features = self.encoder.forward_features(x)[:, 1:, :]
        batch = x.shape[0]
        features = features.permute(0, 2, 1).reshape(batch, 192, 14, 14)
        return self.decoder(features)

# 3. 모델 2: CNN Baseline (Simple U-Net style)
class CNNCoverageModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Encoder (Downsampling)
        self.enc1 = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)) # 224->112
        self.enc2 = nn.Sequential(nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)) # 112->56
        self.enc3 = nn.Sequential(nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)) # 56->28
        self.enc4 = nn.Sequential(nn.Conv2d(128, 192, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)) # 28->14 (ViT와 같은 크기로 맞춤)
        
        # Decoder (Upsampling) - ViT와 동일한 구조 사용 (공정한 비교)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(192, 128, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 4, 2, 1)
        )
    def forward(self, x):
        x = self.enc1(x)
        x = self.enc2(x)
        x = self.enc3(x)
        x = self.enc4(x) # (Batch, 192, 14, 14) -> ViT Encoder 출력과 동일한 형태
        return self.decoder(x)

# 4. IoU 계산
def calculate_iou(pred, target):
    pred_mask = (torch.sigmoid(pred) > 0.5).float()
    inter = (pred_mask * target).sum()
    union = pred_mask.sum() + target.sum() - inter
    if union == 0: return 1.0
    return inter / union

# 5. 통합 학습 함수
def train_and_eval(model_name, model, train_loader, val_loader):
    model = model.to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.BCEWithLogitsLoss()
    
    history = {'train_loss': [], 'val_iou': []}
    
    print(f"\n🚀 [{model_name}] 학습 시작...")
    for epoch in range(EPOCHS):
        model.train()
        t_loss = 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            out = model(inputs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            t_loss += loss.item()
            
        # Validation
        model.eval()
        v_iou = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                out = model(inputs)
                v_iou += calculate_iou(out, labels).item()
        
        avg_iou = v_iou / len(val_loader)
        history['train_loss'].append(t_loss / len(train_loader))
        history['val_iou'].append(avg_iou)
        print(f"[{model_name}] Epoch {epoch+1}: Val IoU = {avg_iou:.4f}")
        
    return history

# 메인 실행
if __name__ == '__main__':
    # 데이터 로드
    ds = CoverageDataset(DATASET_PATH)
    train_size = int(0.8 * len(ds))
    val_size = len(ds) - train_size
    tr_ds, val_ds = random_split(ds, [train_size, val_size])
    tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    
    # 두 모델 학습
    vit_hist = train_and_eval("ViT-Tiny", ViTCoverageModel(), tr_loader, val_loader)
    cnn_hist = train_and_eval("CNN-Baseline", CNNCoverageModel(), tr_loader, val_loader)
    
    # 결과 시각화 (비교 그래프)
    plt.figure(figsize=(10, 5))
    plt.plot(vit_hist['val_iou'], label=f'ViT (Best: {max(vit_hist["val_iou"]):.4f})', linewidth=2)
    plt.plot(cnn_hist['val_iou'], label=f'CNN (Best: {max(cnn_hist["val_iou"]):.4f})', linestyle='--')
    plt.title("Performance Comparison: ViT vs CNN")
    plt.xlabel("Epochs")
    plt.ylabel("Validation IoU")
    plt.legend()
    plt.grid(True)
    plt.savefig("comparison_result.png")
    print("\n✅ 비교 실험 완료! 'comparison_result.png' 확인하세요.")