import os
import cv2
import numpy as np
import heapq
from tqdm import tqdm

# ==========================================
INPUT_FOLDER = './resized_data'
OUTPUT_FILE = '5g_dataset_final.npy'
IMG_SIZE = 224
WALL_ATTENUATION = 15
FREE_SPACE_LOSS = 1
COVERAGE_THRESHOLD = 60
# ==========================================


def get_building_interior_mask(binary_map):
    
    h, w = binary_map.shape
    
    # 1. 벽(검은색)을 찾기 위해 반전 (벽=255, 배경=0)
    # 이미지가 (벽:0~128, 빈공간:128~255)라고 가정
    inverted = cv2.bitwise_not(binary_map)
    
    # 2. 벽이 끊어져 있을 수 있으니 살짝 부풀려서 '닫힌 도형'으로 만듦
    kernel = np.ones((3,3), np.uint8)
    dilated = cv2.dilate(inverted, kernel, iterations=2)
    
    # 3. 외곽선(Contour) 찾기
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return None
        
    # 4. 가장 큰 외곽선을 '건물 외벽'으로 가정
    max_cnt = max(contours, key=cv2.contourArea)
    
    # 5. 그 내부를 꽉 채운 마스크 생성
    interior_mask = np.zeros_like(binary_map)
    cv2.drawContours(interior_mask, [max_cnt], -1, 255, -1) # 내부 채우기
    
    # 6. 실제 '방(Room)'은 (내부 마스크) AND (원래 흰색 빈공간)
    # 즉, 건물 영역 안에 있으면서 벽이 아닌 곳
    real_rooms_mask = cv2.bitwise_and(interior_mask, binary_map)
    
    return real_rooms_mask

def simulate_propagation(binary_map, start_node):
    h, w = binary_map.shape
    loss_map = np.full((h, w), np.inf)
    loss_map[start_node] = 0
    pq = [(0, start_node[0], start_node[1])]
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    
    while pq:
        current_loss, y, x = heapq.heappop(pq)
        if current_loss > loss_map[y, x]: continue
        
        for dy, dx in directions:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w:
                is_wall = binary_map[ny, nx] < 128
                step_loss = WALL_ATTENUATION if is_wall else FREE_SPACE_LOSS
                new_loss = current_loss + step_loss
                if new_loss < loss_map[ny, nx]:
                    loss_map[ny, nx] = new_loss
                    heapq.heappush(pq, (new_loss, ny, nx))
    return loss_map

def main():
    files = [f for f in os.listdir(INPUT_FOLDER) if f.endswith('.png')]
    dataset = []
    
    print(f"📡 데이터 재생성 시작 (총 {len(files)}장) - 건물 내부 강제 배치 적용")

    for file in tqdm(files):
        try:
            img_path = os.path.join(INPUT_FOLDER, file)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None: continue
            if img.shape != (IMG_SIZE, IMG_SIZE):
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            
            _, binary_map = cv2.threshold(img, 200, 255, cv2.THRESH_BINARY)
            
            # 도면 전체에서 빈 곳을 찾는 게 아니라, '건물 안'에서만 찾음
            room_mask = get_building_interior_mask(binary_map)
            
            if room_mask is None: continue
            
            # 건물 내부(255)인 좌표들만 추출
            valid_coords = np.argwhere(room_mask > 128)
            
            if len(valid_coords) == 0: continue
            
            bs_idx = np.random.randint(len(valid_coords))
            bs_y, bs_x = valid_coords[bs_idx]
            
            # 시뮬레이션
            loss_map = simulate_propagation(binary_map, (bs_y, bs_x))
            
            norm_floorplan = img.astype(np.float32) / 255.0
            bs_map = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
            cv2.circle(bs_map, (bs_x, bs_y), 5, 1.0, -1)
            bs_map = cv2.GaussianBlur(bs_map, (15, 15), 0)
            if bs_map.max() > 0: bs_map /= bs_map.max()

            coverage_mask = (loss_map > COVERAGE_THRESHOLD).astype(np.float32)

            dataset.append({
                'floorplan': norm_floorplan,
                'bs_map': bs_map,
                'label': coverage_mask
            })
            
        except Exception as e:
            pass

    np.save(OUTPUT_FILE, dataset)
    print(f"\n🎉 데이터셋 수정 완료! 저장 파일: {OUTPUT_FILE}")
    print(f"총 데이터 개수: {len(dataset)}개")

if __name__ == '__main__':
    main()