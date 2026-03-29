import io

import torch
import torch.nn as nn
import uvicorn
from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException
from torchvision import transforms, models

app = FastAPI(title="貓狗分類器 ResNet API")


# --- 第一步：載入 ResNet 模型 ---
def load_model():
    # 建立 ResNet18 骨架
    model = models.resnet18(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 2)

    try:
        # 載入原始權重
        state_dict = torch.load("models/cat_dog_model.pth", map_location=torch.device('mps'))

        # --- 核心修正：移除 "resnet." 前綴 ---
        # 這是因為你訓練時模型被包裹在另一個 Class 下
        from collections import OrderedDict
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            name = k.replace("resnet.", "")  # 去掉前綴
            new_state_dict[name] = v

        model.load_state_dict(new_state_dict)
        model.eval()
        print("✅ 模型權重修正並載入成功！")
        return model
    except Exception as e:
        print(f"❌ 載入失敗：{e}")
        return None


model = load_model()

# --- 第二步：定義你提供的數據流水線 (Transforms) ---
data_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# 類別標籤對照
CLASS_NAMES = ["Cat", "Dog"]


@app.get("/")
def read_root():
    return {"message": "Cat vs Dog Classifier API is Model is Ready!"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # 檢查是否為圖片格式
    if file.content_type not in ["image/jpeg", "image/png"]:
        raise HTTPException(status_code=400, detail="只接受 JPG 或 PNG 格式的圖片")

    try:
        # 1. 讀取並轉換圖片（處理透明度問題，統一轉 RGB）
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data)).convert('RGB')

        # 2. 執行預處理
        input_tensor = data_transform(image)
        input_batch = input_tensor.unsqueeze(0)  # 擴增為 (1, 3, 224, 224)

        # 3. 模型推論
        with torch.no_grad():
            output = model(input_batch)

        # 4. 計算機率與結果
        probabilities = torch.nn.functional.softmax(output[0], dim=0)
        confidence, index = torch.max(probabilities, 0)

        return {
            "filename": file.filename,
            "prediction": CLASS_NAMES[index.item()],
            "confidence": f"{confidence.item() * 100:.2f}%",
        }

    except Exception as e:
        return {"error": str(e)}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
