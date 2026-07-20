import tensorflow as tf
import numpy as np

from tensorflow.keras.preprocessing import image

from tensorflow.keras.applications.efficientnet import preprocess_input



# Load new model

model=tf.keras.models.load_model(

    "ai_detector_model.keras"

)



# Change image path here

image_path=r"C:\Users\reeth\OneDrive\Documents\DeepfakeDetectionApp\dataset\test\real\re11_frame_96a6a4f0.jpg"



img=image.load_img(

    image_path,

    target_size=(224,224)

)



img_array=image.img_to_array(img)


img_array=np.expand_dims(

    img_array,

    axis=0

)



img_array=preprocess_input(

    img_array

)



prediction=model.predict(

    img_array

)



score=float(

    prediction[0][0]

)



print()

print("Raw Prediction:",score)

print()



if score < 0.5:


    print("Prediction : AI Generated Image")

    print(
        "Confidence :",
        round((1-score)*100,2),
        "%"
    )



else:


    print("Prediction : Real Image")

    print(
        "Confidence :",
        round(score*100,2),
        "%"
    )