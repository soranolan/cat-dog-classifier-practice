import os
import torch
from PIL import Image
from torchvision import transforms
from cat_dog_classifier.model import CatDogModel


def predict():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

    test_root = 'data/test'
    model_path = 'models/cat_dog_model.pth'
    class_names = ['cat', 'dog']

    model = CatDogModel(num_classes=2).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    total_count = 0
    wrong_count = 0
    matrix = [[0, 0], [0, 0]]

    print(f"🚀 開始全面考核：{test_root}")
    print(" (僅顯示預測錯誤的項目與完整路徑)\n")

    for root, dirs, files in os.walk(test_root):
        for img_name in files:
            if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                # 這裡就是完整路徑
                img_path = os.path.join(root, img_name)
                actual_label = os.path.basename(root)

                try:
                    actual_idx = class_names.index(actual_label)
                    img = Image.open(img_path).convert('RGB')
                    img_tensor = preprocess(img).unsqueeze(0).to(device)

                    with torch.no_grad():
                        outputs = model(img_tensor)
                        _, predicted = torch.max(outputs, 1)
                        pred_idx = predicted.item()
                        pred_label = class_names[pred_idx]

                    total_count += 1
                    matrix[actual_idx][pred_idx] += 1

                    if actual_label != pred_label:
                        wrong_count += 1
                        # 修改重點：印出 img_path 方便直接點擊查看
                        print(f"❌ [真:{actual_label:3s} | 猜:{pred_label:3s}] 路徑: {img_path}")

                except Exception as e:
                    print(f"⚠️ 無法讀取檔案 {img_path}: {e}")

    # --- 最終報告 ---
    if total_count > 0:
        accuracy = (total_count - wrong_count) / total_count * 100

        print("\n" + "=" * 50)
        print(f"📊 考核總結報告")
        print(f"總測試張數: {total_count}")
        print(f"正確率:     {accuracy:.2f}%")
        print("-" * 50)
        print("📈 混淆矩陣 (Confusion Matrix):")
        print("            預測 貓    預測 狗")
        print(f"實際 貓對列:  {matrix[0][0]:<8d} {matrix[0][1]:<8d}")
        print(f"實際 狗對列:  {matrix[1][0]:<8d} {matrix[1][1]:<8d}")
        print("-" * 50)
        print("💡 提示：你可以直接點擊上方 ❌ 的路徑來檢查為何模型會看錯。")
        print("=" * 50)
    else:
        print("❌ 找不到任何圖片檔案！")


if __name__ == "__main__":
    predict()