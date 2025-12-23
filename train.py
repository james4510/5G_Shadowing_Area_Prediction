import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import timm
import matplotlib.pyplot as plt
from tqdm import tqdm
import os

# ==========================================
DATASET_PATH = '5g_dataset_final.npy'
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
EPOCHS = 40
DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
# ==========================================

print(f"🔥 학습 장치(Device): {DEVICE}")

# 1. 데이터셋 클래스 정의
class CoverageDataset(Dataset):
    def __init__(self, npy_file):
        self.data = np.load(npy_file, allow_pickle=True)
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # 입력 데이터 구성 (3채널: 평면도, BS위치, 평면도)
        floorplan = item['floorplan']
        bs_map = item['bs_map']
        
        # (224, 224) -> (3, 224, 224)
        # 채널 1: 평면도 (구조 정보)
        # 채널 2: BS 히트맵 (기지국 위치 정보)
        # 채널 3: 평면도 (채널 수 맞추기용 복사)
        input_tensor = np.stack([floorplan, bs_map, floorplan], axis=0)
        
        # 정답 데이터 (1, 224, 224)
        label_tensor = item['label'][np.newaxis, :, :]
        
        return torch.tensor(input_tensor, dtype=torch.float32), \
               torch.tensor(label_tensor, dtype=torch.float32)

# 2. 모델 정의 (ViT Encoder + Decoder)
class ViTCoverageModel(nn.Module):
    def __init__(self):
        super().__init__()
        
        
        # Encoder: Pre-trained ViT
        self.encoder = timm.create_model('vit_tiny_patch16_224', pretrained=True)
        
        self.decoder = nn.Sequential(
            # 입력: (Batch, 192, 14, 14) 형태로 변환 후 들어옴
            nn.ConvTranspose2d(192, 128, kernel_size=4, stride=2, padding=1), # 14 -> 28
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # 28 -> 56
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),   # 56 -> 112
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),    # 112 -> 224
            # 마지막은 Sigmoid 없이 Logits 출력
        )
        
    def forward(self, x):
        # ViT Encoder 통과
        # forward_features는 (Batch, 197, 192) 모양을 반환함 (197 = 1 class token + 196 patches)
        features = self.encoder.forward_features(x)
        
        # Class token(맨 앞 1개) 제거 -> (Batch, 196, 192)
        features = features[:, 1:, :]
        
        # 2D 이미지 형태로 변환 (Batch, 192, 14, 14)
        # 196개 패치 = 14 * 14
        batch_size = x.shape[0]
        features = features.permute(0, 2, 1).reshape(batch_size, 192, 14, 14)
        
        # Decoder 통과
        output = self.decoder(features)
        return output

# 3. IoU (Intersection over Union) 계산 함수
def calculate_iou(pred, target, threshold=0.5):
    # Sigmoid 확률 -> 0/1 이진화
    pred_mask = (torch.sigmoid(pred) > threshold).float()
    
    intersection = (pred_mask * target).sum()
    union = pred_mask.sum() + target.sum() - intersection
    
    if union == 0:
        return 1.0
    return intersection / union

# 4. 학습 메인 함수
def train():
    # 데이터 로드
    full_dataset = CoverageDataset(DATASET_PATH)
    
    # Train/Val 분리 (9:1)
    train_size = int(0.9 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(full_dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    print(f"학습 데이터: {len(train_dataset)}개, 검증 데이터: {len(val_dataset)}개")
    
    # 모델, 손실함수, 최적화
    model = ViTCoverageModel().to(DEVICE)
    criterion = nn.BCEWithLogitsLoss() # 이진 분류 손실
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    best_iou = 0.0
    
    # 학습 루프
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        for inputs, labels in loop:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            loop.set_postfix(loss=loss.item())
            
        # 검증 (Validation)
        model.eval()
        val_iou = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
                val_iou += calculate_iou(outputs, labels).item()
        
        avg_val_iou = val_iou / len(val_loader)
        print(f"Epoch {epoch+1} 완료 - Train Loss: {train_loss/len(train_loader):.4f}, Val IoU: {avg_val_iou:.4f}")
        
        # 최고 성능 모델 저장
        if avg_val_iou > best_iou:
            best_iou = avg_val_iou
            torch.save(model.state_dict(), "best_vit_model.pth")
            print("모델 저장 완료 (Best IoU 갱신)")

    print("✅ 모든 학습이 완료되었습니다!")

if __name__ == '__main__':
    train()