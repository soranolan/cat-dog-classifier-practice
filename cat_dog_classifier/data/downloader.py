import kagglehub

# Download latest version
# https://www.kaggle.com/datasets/bhavikjikadara/dog-and-cat-classification-dataset/data
path = kagglehub.dataset_download("bhavikjikadara/dog-and-cat-classification-dataset")

# /Users/wcdi.sam/.cache/kagglehub/datasets/bhavikjikadara/dog-and-cat-classification-dataset/versions/1
print("Path to dataset files:", path)