import os
import random
import shutil

random.seed(42)

SOURCE_FAKE = "dataset/fake"
SOURCE_REAL = "dataset/real"

TRAIN_FAKE = "dataset/train/fake"
TEST_FAKE = "dataset/test/fake"

TRAIN_REAL = "dataset/train/real"
TEST_REAL = "dataset/test/real"

# Create folders
for folder in [TRAIN_FAKE, TEST_FAKE, TRAIN_REAL, TEST_REAL]:
    os.makedirs(folder, exist_ok=True)


def split_images(source, train_dest, test_dest):

    images = []

    for file in os.listdir(source):
        if file.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
            images.append(file)

    random.shuffle(images)

    split_index = int(len(images) * 0.8)

    train_images = images[:split_index]
    test_images = images[split_index:]

    print(f"\nSource Folder : {source}")
    print(f"Total Images  : {len(images)}")
    print(f"Training      : {len(train_images)}")
    print(f"Testing       : {len(test_images)}")

    for img in train_images:
        shutil.copy(
            os.path.join(source, img),
            os.path.join(train_dest, img)
        )

    for img in test_images:
        shutil.copy(
            os.path.join(source, img),
            os.path.join(test_dest, img)
        )


split_images(SOURCE_FAKE, TRAIN_FAKE, TEST_FAKE)
split_images(SOURCE_REAL, TRAIN_REAL, TEST_REAL)

print("\nDataset Split Successfully!")