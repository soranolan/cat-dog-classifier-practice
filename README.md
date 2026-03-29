# 🐶🐱 貓狗分類器 (Cat vs Dog Classifier)

> 📝 **關於此專案**
> 這是一個個人的**自我練習**專案，主要為了學習和熟悉 PyTorch 電腦視覺模型訓練流程以及 FastAPI 模型部署。

這是一個基於 PyTorch 和 ResNet18 的影像分類專案，用於區分貓和狗。專案包含了從資料集下載、資料前處理與分割、模型訓練、模型評估，到使用 FastAPI 進行輕量級 API 部署的完整流程。

## 📂 專案結構

- **`README.md`**: 專案說明文件（本檔案）。
- **`cat_dog_classifier/data/downloader.py`**: 從 Kaggle 下載貓狗分類資料集的腳本。
- **`cat_dog_classifier/data/preprocessor.py`**: 根據特定比例將下載的資料集分割為訓練集 (`train`)、驗證集 (`val`) 和測試集 (`test`) 的腳本。
- **`cat_dog_classifier/data/restorer.py`**: 一個實用的工具，可以將 `val` 和 `test` 中的所有圖片移回 `train` 資料夾，方便日後重新分割資料集。
- **`cat_dog_classifier/dataset.py`**: 定義資料前處理流程 (Transforms) 和資料載入器 (DataLoader)。
- **`cat_dog_classifier/model.py`**: 核心神經網路架構，基於預先訓練的 ResNet18 使用遷移學習建構。
- **`train.py`**: 模型訓練腳本，負責執行模型訓練和驗證，並將最佳模型權重存為 `models/cat_dog_model.pth`。
- **`predict.py`**: 模型評估腳本，載入訓練好的模型在測試集上進行全面評估，並印出混淆矩陣 (Confusion Matrix) 和整體準確率 (Accuracy)。
- **`api.py`**: 伺服器 API 腳本，使用 FastAPI 提供 `/predict` 端點，允許使用者上傳圖片並獲得即時預測結果。

## ⚙️ 環境需求

請確保您的 Python 環境中已安裝以下主要套件：
- `torch`, `torchvision`
- `fastapi`, `uvicorn`, `python-multipart` (用於 API)
- `Pillow` (用於影像處理)
- `kagglehub` (用於下載資料集)

## 🚀 快速開始指南

### 1. 下載並準備資料集
執行下載腳本從 Kaggle 取得資料集：
```bash
python cat_dog_classifier/data/downloader.py
```
*(注意：您需要將下載的圖片整理到專案內的 `data/train/cat` 和 `data/train/dog` 資料夾中作為初始狀態。)*

接著，為了分割出驗證集和測試集，請執行：
```bash
python cat_dog_classifier/data/preprocessor.py
```
> 如果您需要重新開始，可以執行 `python cat_dog_classifier/data/restorer.py` 將所有圖片還原回 `train`。

### 2. 訓練模型
執行以下腳本開始訓練（完成後會在 `models/` 目錄下產生 `cat_dog_model.pth`）：
```bash
python train.py
```

### 3. 評估模型
在分割好的測試集 (`data/test`) 上評估模型效能：
```bash
python predict.py
```

### 4. 啟動 API 服務進行即時預測
使用 FastAPI 啟動本機伺服器：
```bash
python api.py
```
啟動後，將提供以下端點：
- **GET `/`**: 檢查 API 狀態。
- **POST `/predict`**: 上傳圖片（JPG 或 PNG 格式），並回傳預測結果（貓或狗）以及信心水準。

您也可以打開 FastAPI 內建的 Swagger 開發者 UI 直接進行測試：
👉 [http://localhost:8000/docs](http://localhost:8000/docs)

---
💡 **效能提示**：本專案程式碼已內建自動偵測並支援 **Apple Silicon (MPS)**、**Nvidia GPU (CUDA)** 或標準 CPU 進行硬體加速運算。
