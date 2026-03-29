import time
import torch
import torch.nn as nn
import torch.optim as optim
from cat_dog_classifier.dataset import get_dataloaders
from cat_dog_classifier.model import CatDogModel


def train_model():
    # --- [配置區] ---
    batch_size = 32
    learning_rate = 0.001
    num_epochs = 1  # 建議多跑幾輪，才能看出驗證集的進步
    train_dir = 'data/train'
    val_dir = 'data/val'  # 已從 test 改為 val

    # --- 1. 設備分配 ---
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"✅ 硬體檢查完成！目前使用設備：{device}")

    # --- 2. 載入資料 ---
    # 接收來自 dataset.py 的 train_loader 與 val_loader
    train_loader, val_loader, class_names = get_dataloaders(
        train_dir,
        val_dir,
        batch_size=batch_size
    )

    print(f"📊 訓練集：{len(train_loader.dataset)} 張 | 驗證集：{len(val_loader.dataset)} 張")
    print(f"📊 類別對應：{class_names}")

    # --- 3. 初始化模型 ---
    model = CatDogModel(num_classes=len(class_names)).to(device)

    # --- 4. 損失函數與優化器 ---
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # --- 5. 正式開始訓練循環 ---
    print(f"🚀 開始訓練...")
    start_time = time.time()

    for epoch in range(num_epochs):
        # --- A. 訓練階段 (Training Phase) ---
        model.train()  # 切換為訓練模式（會更新權重）
        running_loss = 0.0

        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if (i + 1) % 10 == 0:  # 稍微調頻率，讓你更快看到進度
                print(f"Epoch [{epoch + 1}/{num_epochs}], Step [{i + 1}/{len(train_loader)}], Loss: {loss.item():.4f}")

        avg_train_loss = running_loss / len(train_loader)

        # --- B. 驗證階段 (Validation Phase / 小考時光) ---
        # 就像老師發下考卷，但不准學生翻書（不更新權重）
        model.eval()  # 切換為評估模式
        correct = 0
        total = 0
        val_loss = 0.0

        with torch.no_grad():  # 關閉梯度計算，省資源
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)

                loss = criterion(outputs, labels)
                val_loss += loss.item()

                # 取出機率最高的那一格作為預測結果
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        avg_val_loss = val_loss / len(val_loader)
        accuracy = 100 * correct / total

        print("-" * 30)
        print(f"🚩 Epoch [{epoch + 1}/{num_epochs}] 總結:")
        print(f"📝 訓練平均誤差: {avg_train_loss:.4f}")
        print(f"📝 驗證平均誤差: {avg_val_loss:.4f}")
        print(f"🎯 驗證集準確率: {accuracy:.2f}%")
        print("-" * 30)

    # --- 6. 訓練結束與儲存 ---
    end_time = time.time()
    torch.save(model.state_dict(), 'models/cat_dog_model.pth')

    print(f"🎉 訓練完成！總耗時: {end_time - start_time:.2f} 秒")
    print("💾 最佳模型（靈魂）已儲存：models/cat_dog_model.pth")


if __name__ == "__main__":
    train_model()