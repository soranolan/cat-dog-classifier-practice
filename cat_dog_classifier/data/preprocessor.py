import random
import shutil
from pathlib import Path


def split_dataset(base_path, category, val_count=1250, test_count=1250):
    dataset_path = Path(base_path)
    train_dir = dataset_path / 'train' / category
    val_dir = dataset_path / 'val' / category  # 新增：驗證集路徑
    test_dir = dataset_path / 'test' / category  # 測試集路徑

    # 1. 確保目錄都存在
    val_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    # 2. 取得目前訓練區所有圖片 (排除非圖片檔案)
    extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    all_train_imgs = [f.name for f in train_dir.iterdir() if f.suffix.lower() in extensions]

    total_needed = val_count + test_count
    if len(all_train_imgs) < total_needed:
        print(f"❌ 錯誤：{category} 圖片不足！需要 {total_needed}，目前只有 {len(all_train_imgs)}")
        return

    # 3. 隨機洗牌，保證公平性
    random.shuffle(all_train_imgs)

    # 4. 進行分配
    # 這裡用串列切片 (Slicing) 分配：前 val_count 張給 val，接下來的給 test
    val_selected = all_train_imgs[:val_count]
    test_selected = all_train_imgs[val_count: total_needed]

    print(f"📦 處理類別 [{category}]:")

    # 執行搬移到 Val
    for img_name in val_selected:
        shutil.move(str(train_dir / img_name), str(val_dir / img_name))
    print(f"  - 已搬移 {val_count} 張到 'val/{category}'")

    # 執行搬移到 Test
    for img_name in test_selected:
        shutil.move(str(train_dir / img_name), str(test_dir / img_name))
    print(f"  - 已搬移 {test_count} 張到 'test/{category}'")


# --- 執行流程 ---
dataset_root = "data"

# 依照 8:1:1 比例建議 (總共 12,500，搬出 1,250 + 1,250)
split_dataset(dataset_root, 'cat', val_count=1250, test_count=1250)
split_dataset(dataset_root, 'dog', val_count=1250, test_count=1250)

print("\n--- ✅ 資料夾重新分配完成 ---")
base = Path(dataset_root)
for folder in ['train', 'val', 'test']:
    count = len(list((base / folder).rglob('*.*')))
    print(f"📍 {folder.capitalize().ljust(6)} 目錄總圖片數: {count}")
