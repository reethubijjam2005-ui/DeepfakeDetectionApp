import tensorflow as tf
from tensorflow.keras.preprocessing import image_dataset_from_directory
from tensorflow.keras.applications.efficientnet import preprocess_input

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

test_dataset = image_dataset_from_directory(
    "dataset/test",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=False
)

test_dataset = test_dataset.map(
    lambda x, y: (preprocess_input(x), y)
)

model = tf.keras.models.load_model("ai_vs_real_model.keras")

loss, accuracy = model.evaluate(test_dataset)

print("\nTest Accuracy:", accuracy)