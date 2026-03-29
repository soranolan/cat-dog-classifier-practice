from torch.utils.data import DataLoader  # 數據加載器，負責多線程讀取與批次打包
from torchvision import transforms, datasets  # torchvision 提供視覺任務常用的工具與資料夾讀取類別

def get_dataloaders(train_dir, val_dir, batch_size=32):
    # --- 1. 定義「物流 SOP / 數據流水線」 (Transforms) ---
    data_transform = transforms.Compose([
        # 第一步：規格化尺寸。ResNet 家族要求輸入必須是 224x224。
        transforms.Resize((224, 224)),

        # 第二步：轉型與重排 (ToTensor)。
        # 1. 將像素從整數 0~255 轉為浮點數 0.0~1.0 (為了精確計算梯度)。
        # 2. 將圖片維度從 HWC (高x寬x色) 轉為 CHW (色x高x寬)。
        transforms.ToTensor(),

        # 第三步：標準化 (Normalize)。
        # 使用 ImageNet 的統計值，讓模型收斂更快。
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # --- 2. 定義「虛擬倉庫」 (Dataset) ---
    # ImageFolder 自動將資料夾名稱（如 cat, dog）映射成標籤索引。
    train_dataset = datasets.ImageFolder(root=train_dir, transform=data_transform)
    val_dataset = datasets.ImageFolder(root=val_dir, transform=data_transform)

    # --- 3. 定義「智慧搬運車」 (DataLoader) ---
    # 訓練集：需要 shuffle=True (打亂順序)，防止模型產生順序偏見。
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # 驗證集：不需要洗牌 (shuffle=False)，我們只需穩定地評估當前模型的準確率。
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # 返回加載器與類別索引映射 (例如 {'cat': 0, 'dog': 1})
    return train_loader, val_loader, train_dataset.class_to_idx