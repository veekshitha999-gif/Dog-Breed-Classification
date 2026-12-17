import os
import shutil
import pandas as pd

# Paths
csv_path = './Dataset/labels.csv'
train_dir = './Dataset/train/'
test_dir = './Dataset/test/'

# Load label map
df = pd.read_csv(csv_path)
df['filename'] = df['id'] + '.jpg'
label_map = dict(zip(df['filename'], df['breed']))

# Function to move images into breed-named subfolders
def organize_images_by_breed(directory, label_map):
    moved = 0
    for filename in os.listdir(directory):
        if filename not in label_map:
            print(f"⚠️ Skipping: {filename} (No label)")
            continue
        breed = label_map[filename]
        breed_folder = os.path.join(directory, breed)
        os.makedirs(breed_folder, exist_ok=True)

        src = os.path.join(directory, filename)
        dst = os.path.join(breed_folder, filename)
        if not os.path.exists(dst):
            shutil.move(src, dst)
            moved += 1
    print(f"✅ Moved {moved} images to breed subfolders in: {directory}")

# Organize both train and test
organize_images_by_breed(train_dir, label_map)
organize_images_by_breed(test_dir, label_map)
