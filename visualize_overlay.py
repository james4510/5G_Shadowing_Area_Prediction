import torch
import numpy as np
import matplotlib.pyplot as plt
import timm
import torch.nn as nn
import cv2
import os


# ==========================================
MODEL_PATH = 'best_vit_model.pth'
DATASET_PATH = '5g_dataset_final.npy'
RESULT_FOLDER = './overlay_results'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
# ==========================================

# 모델 클래스
class ViTCoverageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = timm.create_model('vit_tiny_patch16_224', pretrained=False)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(192, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),
        )
    def forward(self, x):
        features = self.encoder.forward_features(x)
        features = features[:, 1:, :]
        batch_size = x.shape[0]
        features = features.permute(0, 2, 1).reshape(batch_size, 192, 14, 14)
        output = self.decoder(features)
        return output

def main():
    if not os.path.exists(RESULT_FOLDER): os.makedirs(RESULT_FOLDER)
    
    # 모델 및 데이터 로드
    model = ViTCoverageModel().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    dataset = np.load(DATASET_PATH, allow_pickle=True)
    
    # 5개 샘플만 뽑아서 오버레이 생성
    indices = np.random.choice(len(dataset), 5, replace=False)
    
    print("🎨 오버레이 이미지 생성 중...")
    
    for i, idx in enumerate(indices):
        item = dataset[idx]
        floorplan = item['floorplan']
        bs_map = item['bs_map']
        
        # 모델 예측
        input_tensor = torch.tensor(np.stack([floorplan, bs_map, floorplan]), dtype=torch.float32).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            output = model(input_tensor)
            pred_prob = torch.sigmoid(output).squeeze().cpu().numpy()
        
        # --- 시각화 (Overlay) ---
        plt.figure(figsize=(8, 8))
        
        # 1. 배경: 평면도 (흑백 -> RGB 변환)
        bg_img = (floorplan * 255).astype(np.uint8)
        bg_img = cv2.cvtColor(bg_img, cv2.COLOR_GRAY2RGB)
        
        # 2. 전경: 예측 히트맵 (컬러맵 적용)
        # 0~1 값을 0~255로 변환
        heatmap = (pred_prob * 255).astype(np.uint8)
        # 색상 입히기 (JET 컬러맵: 파랑(낮음) -> 빨강(높음))
        # 우리는 1이 음영지역이므로, 빨간색이 '음영'으로 표시됨
        colored_heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        
        # 3. 이미지 합성 (가중치: 평면도 0.6 + 히트맵 0.4)
        overlay = cv2.addWeighted(bg_img, 0.6, colored_heatmap, 0.4, 0)
        
        # 4. 기지국 위치 표시
        bs_y, bs_x = np.unravel_index(np.argmax(bs_map), bs_map.shape)
        cv2.circle(overlay, (bs_x, bs_y), 5, (0, 255, 0), -1) # 초록색 점
        cv2.circle(overlay, (bs_x, bs_y), 7, (255, 255, 255), 2) # 흰색 테두리
        
        plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
        plt.title("Coverage Prediction Overlay", fontsize=15)
        plt.axis('off')
        
        save_path = os.path.join(RESULT_FOLDER, f"overlay_{i}.png")
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
        plt.close()
        print(f"저장 완료: {save_path}")

if __name__ == '__main__':
    main()