import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import timm
import os
import cv2

# ==========================================
# [설정]
MODEL_PATH = 'best_vit_model.pth'   # 학습된 모델 파일
DATASET_PATH = '5g_dataset_final.npy' # 데이터셋 파일
RESULT_FOLDER = './results'         # 결과 이미지 저장할 폴더
NUM_SAMPLES = 10                    # 테스트할 샘플 개수
DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
# ==========================================
 
# 1. 모델 클래스 정의 (학습때와 똑같이 있어야 함)
class ViTCoverageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = timm.create_model('vit_tiny_patch16_224', pretrained=False) # 로드할 땐 pretrained=False 해도 됨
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

# 2. IoU 계산 함수
def calculate_iou(pred_mask, true_mask):
    intersection = (pred_mask * true_mask).sum()
    union = pred_mask.sum() + true_mask.sum() - intersection
    if union == 0: return 1.0
    return intersection / union

def main():
    # 폴더 생성
    if not os.path.exists(RESULT_FOLDER):
        os.makedirs(RESULT_FOLDER)

    print(f"📂 모델 로드 중... ({MODEL_PATH})")
    model = ViTCoverageModel().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    print(f"📂 데이터셋 로드 중... ({DATASET_PATH})")
    dataset = np.load(DATASET_PATH, allow_pickle=True)
    
    # 랜덤하게 샘플 뽑기
    indices = np.random.choice(len(dataset), NUM_SAMPLES, replace=False)
    
    print("🎨 결과 이미지 생성 시작...")
    
    total_iou = 0
    
    for i, idx in enumerate(indices):
        item = dataset[idx]
        
        # 데이터 전처리 (Train과 동일)
        floorplan = item['floorplan']
        bs_map = item['bs_map']
        gt_label = item['label']
        
        # 모델 입력 만들기 (3채널)
        input_np = np.stack([floorplan, bs_map, floorplan], axis=0)
        input_tensor = torch.tensor(input_np, dtype=torch.float32).unsqueeze(0).to(DEVICE) # (1, 3, 224, 224)
        
        # 예측 (Inference)
        with torch.no_grad():
            output = model(input_tensor)
            pred_prob = torch.sigmoid(output).squeeze().cpu().numpy() # 0~1 확률값
            pred_mask = (pred_prob > 0.5).astype(np.float32) # 0 or 1 이진화
            
        # IoU 계산
        iou = calculate_iou(pred_mask, gt_label)
        total_iou += iou
        
        # === 시각화 (Visualization) ===
        plt.figure(figsize=(12, 4))
        
        # 1. 입력 평면도 + BS 위치 (빨간점)
        plt.subplot(1, 3, 1)
        # 흑백 평면도를 RGB로 변환해서 표시
        display_img = cv2.cvtColor((floorplan * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
        # BS 위치 찾기 (Heatmap에서 가장 밝은 곳)
        bs_y, bs_x = np.unravel_index(np.argmax(bs_map), bs_map.shape)
        cv2.circle(display_img, (bs_x, bs_y), 5, (255, 0, 0), -1) # 빨간점
        
        plt.imshow(display_img)
        plt.title("Input Floorplan + BS (Red)")
        plt.axis('off')
        
        # 2. 정답 (Ground Truth) - 음영지역
        plt.subplot(1, 3, 2)
        plt.imshow(gt_label, cmap='jet', vmin=0, vmax=1)
        plt.title("Ground Truth (Coverage Hole)")
        plt.axis('off')
        
        # 3. 예측 결과 (Prediction)
        plt.subplot(1, 3, 3)
        plt.imshow(pred_prob, cmap='jet', vmin=0, vmax=1)
        plt.title(f"AI Prediction (IoU: {iou:.2f})")
        plt.axis('off')
        
        # 저장
        save_path = os.path.join(RESULT_FOLDER, f"result_{i+1}_iou_{iou:.2f}.png")
        plt.savefig(save_path)
        plt.close()
        
        print(f"[{i+1}/{NUM_SAMPLES}] 저장 완료: {save_path} (IoU: {iou:.4f})")

    print(f"\n✅ 평균 IoU: {total_iou / NUM_SAMPLES:.4f}")
    print(f"이미지가 '{RESULT_FOLDER}' 폴더에 저장되었습니다.")

if __name__ == '__main__':
    main()