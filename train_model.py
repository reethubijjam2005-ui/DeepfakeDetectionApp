import tensorflow as tf

from tensorflow.keras.preprocessing import image_dataset_from_directory

from tensorflow.keras.applications import EfficientNetB0

from tensorflow.keras.applications.efficientnet import preprocess_input

from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import (
    GlobalAveragePooling2D,
    Dense,
    Dropout,
    RandomFlip,
    RandomRotation,
    RandomZoom,
    BatchNormalization
)

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)



# ==========================
# Configuration
# ==========================

IMG_SIZE=(224,224)

BATCH_SIZE=16

EPOCHS=30


train_dir="dataset/train"

test_dir="dataset/test"



# ==========================
# Dataset
# ==========================

train_dataset=image_dataset_from_directory(

    train_dir,

    image_size=IMG_SIZE,

    batch_size=BATCH_SIZE,

    label_mode="binary",

    shuffle=True

)



test_dataset=image_dataset_from_directory(

    test_dir,

    image_size=IMG_SIZE,

    batch_size=BATCH_SIZE,

    label_mode="binary",

    shuffle=False

)



print("\nCLASS ORDER:")
print(train_dataset.class_names)



# ==========================
# Preprocessing
# ==========================

train_dataset=train_dataset.map(

lambda x,y:(preprocess_input(x),y)

)


test_dataset=test_dataset.map(

lambda x,y:(preprocess_input(x),y)

)



# Speed improvement

AUTOTUNE=tf.data.AUTOTUNE


train_dataset=train_dataset.prefetch(AUTOTUNE)

test_dataset=test_dataset.prefetch(AUTOTUNE)



# ==========================
# Augmentation
# ==========================


augmentation=Sequential([

RandomFlip("horizontal"),

RandomRotation(0.15),

RandomZoom(0.15)

])



# ==========================
# EfficientNet
# ==========================


base_model=EfficientNetB0(

weights="imagenet",

include_top=False,

input_shape=(224,224,3)

)



# Freeze most layers

base_model.trainable=True


for layer in base_model.layers[:-50]:

    layer.trainable=False



# ==========================
# Model
# ==========================


model=Sequential([


augmentation,


base_model,


GlobalAveragePooling2D(),


BatchNormalization(),


Dense(
128,
activation="relu"
),


Dropout(0.5),


Dense(
1,
activation="sigmoid"
)


])



# ==========================
# Compile
# ==========================


model.compile(

optimizer=tf.keras.optimizers.Adam(

learning_rate=0.000005

),

loss="binary_crossentropy",

metrics=[
"accuracy"
]

)



model.summary()



# ==========================
# Callbacks
# ==========================


checkpoint=ModelCheckpoint(

"ai_detector_model.keras",

monitor="val_accuracy",

save_best_only=True,

mode="max",

verbose=1

)



early_stop=EarlyStopping(

monitor="val_loss",

patience=7,

restore_best_weights=True

)



reduce_lr=ReduceLROnPlateau(

monitor="val_loss",

factor=0.2,

patience=3,

verbose=1

)



# ==========================
# Train
# ==========================


history=model.fit(

train_dataset,

validation_data=test_dataset,

epochs=EPOCHS,

callbacks=[

checkpoint,

early_stop,

reduce_lr

]

)



model.save(

"final_ai_detector_model.keras"

)


print("\nTRAINING COMPLETED")
