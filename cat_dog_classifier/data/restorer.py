import shutil
from pathlib import Path


def restore_to_train(base_path):
    # 改名為 root_path，避免與全域變數 base 衝突
    root_path = Path(base_path)
    categories = ['cat', 'dog']
    # 這裡定義我們要從哪些「臨時倉庫」搬回 train
    source_folders = ['val', 'test']

    for category in categories:
        train_dir = root_path / 'train' / category
        train_dir.mkdir(parents=True, exist_ok=True)

        for folder in source_folders:
            source_dir = root_path / folder / category

            # 檢查該資料夾是否存在且有檔案
            if source_dir.exists():
                images = [f for f in source_dir.iterdir() if f.suffix.lower() in ['.jpg', '.jpeg', '.png']]

                if images:
                    print(f"🔄 正在將 {len(images)} 張 {category} 從 [{folder}] 搬回 [train]...")
                    for img in images:
                        # 使用 Path 物件直接操作，更現代的寫法
                        shutil.move(str(img), str(train_dir / img.name))
                else:
                    print(f"⚪ {category} 的 [{folder}] 區已經是空的。")


# --- 執行流程 ---
dataset_root = "data"
restore_to_train(dataset_root)

print("\n✨ 所有圖片已歸位至 Train 區完成！")

# 最後檢查一下總數，這裡我們用 base，沒關係，因為它在全域
base = Path(dataset_root)
for check_folder in ['train', 'val', 'test']:
    count = len(list((base / check_folder).rglob('*.[jJ][pP][gG]')))  # 包含大小寫 jpg
    print(f"📍 {check_folder.capitalize().ljust(6)} 目前數量: {count}")
