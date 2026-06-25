import torch
import numpy as np
from monai.transforms import (
    Compose,
    ScaleIntensityd,
    RandRotated,
    RandFlipd
)
from monai.data import Dataset, DataLoader

# ==========================================
# 1. 2D細胞画像用の前処理・データ拡張パイプライン
# ==========================================
cell_train_transforms = Compose(
    [
        ScaleIntensityd(keys=["image"]), # 顕微鏡の輝度の0~1に正規化
        
        # 2Dなので、回転は平面の1つの角度（range_x）だけで指定
        RandRotated(
            keys=["image", "label"],
            range_x=0.78, # 最大45度までランダム回転
            prob=0.5,
            mode=["bilinear", "nearest"]
        ),
        # 左右反転（細胞画像は、CTと異なり左右反転しても医学的矛盾は生じない）
        # RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1)
    ]
)

print("[+] 細胞プロジェクト用の2Dパイプラインの定義に成功しました！")

# ==========================================
# 2. 密集した「細胞の核」のダミーデータ作成 (2D)
# ==========================================
# 形状：[チャンネル=1, 縦=128, 横=128]（高解像度な2Dシート）
mock_image = np.random.rand(1, 128, 128).astype(np.float32) * 0.2
mock_label = np.zeros((1, 128, 128), dtype=np.float32)

# 画像の中に、丸い細胞（核）を3個ほど人工的に配置
# 細胞1
Y1, X1 = np.ogrid[:128, :128]
dist_from_center1 = (Y1 - 40)**2 + (X1 - 40)**2
mock_label[0, dist_from_center1 <= 15**2] = 1.0 #半径15の丸い細胞
mock_image[0, dist_from_center1 <= 15**2] += 0.6 # 細胞の部分を明るくする

# 細胞2（隣に密集させる）
dist_from_center2 = (Y1 - 45)**2 + (X1 - 70)**2
mock_label[0, dist_from_center2 <= 12**2] = 1.0 
mock_image[0, dist_from_center2 <= 12**2] += 0.5

# 細胞3
dist_from_center3 = (Y1 - 80)**2 + (X1 - 55)**2
mock_label[0, dist_from_center3 <= 18**2] = 1.0
mock_image[0, dist_from_center3 <= 18**2] += 0.7

cell_data = [{"image": mock_image, "label": mock_label}]

# ==========================================
# 3. Dataset と DataLoader の構築
# ==========================================
cell_ds = Dataset(data=cell_data, transform=cell_train_transforms)
cell_loader = DataLoader(cell_ds, batch_size=1)

# テスト呼び出し
print("[🚀] 新しい lpixel フォルダで、細胞データローダーをテストします...")
for batch in cell_loader:
    img = batch["image"]
    lbl = batch["label"]
    print(f" 📦 吐き出された画像の形状: {img.shape} -> [バッチ, チャンネル, H, W]")
    print(f" 🏷️ 吐き出されたマスクの形状: {lbl.shape}")
    print(f" 🔬 マスク内の細胞ピクセル数: {lbl.sum().item():.0f}")

print("\n[🎉] パイプラインの初期テストが正常に通りました！")