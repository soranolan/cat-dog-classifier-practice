# 核心神經網路模組：提供所有構建網路的基礎類別（如 nn.Module, nn.Linear）
import torch.nn as nn

# 視覺模型庫：內建許多大廠（如 Google, Facebook）開源出的經典模型架構與預訓練權重
from torchvision import models


class CatDogModel(nn.Module):
    def __init__(self, num_classes=2):
        """
        [構造函數]
        用途：定義模型會用到的「零件」。
        就像 Java 的 Class 屬性初始化，這裡定義了我們要用的「大腦」與「出口」。
        """
        # 調用父類別 nn.Module 的建構子，這是 PyTorch 的強制要求
        super(CatDogModel, self).__init__()

        # 1. 載入 ResNet18 模型
        # weights='IMAGENET1K_V1'：這會自動去 PyTorch 伺服器下載已經訓練好的「參數」。
        # 這些參數讓模型具備了辨識「形狀、顏色、紋理」的能力。
        self.resnet = models.resnet18(weights='IMAGENET1K_V1')

        # 2. 探測結構
        # 我們需要知道「眼睛（卷積層）」最後輸出的數據維度是多少。
        # 在 ResNet18 中，這個值固定是 512。
        num_ftrs = self.resnet.fc.in_features

        # 3. 執行「手術」：替換最後一層
        # nn.Linear(512, 2)：建立一個新的全連接層。
        # 它的輸入是 512 個特徵，輸出是 2 個數值（代表貓與狗的信心分數）。
        # 注意：這一行執行完，這層的參數會變成「隨機初始值」。
        self.resnet.fc = nn.Linear(num_ftrs, num_classes)

    def forward(self, x):
        """
        [前向傳播]
        用途：定義資料的「路徑」。
        x : 代表輸入的圖片數據 (Tensor)。
        """
        # 資料流進我們改裝過的 ResNet，最後從那 2 個新出口出來
        return self.resnet(x)


# 測試區塊：當你直接執行這個 .py 檔時會跑這裡
if __name__ == "__main__":
    # 實例化模型
    model = CatDogModel()

    print("--- 模型手術成功 ---")
    # 印出最後一層，確認是否已經變成 out_features=2
    print(f"最後一層結構: {model.resnet.fc}")

    # 印出完整架構（你會看到密密麻麻的捲積層，最下面是你的新 fc 層）
    print(model)