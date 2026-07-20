from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import os

from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input


app = Flask(__name__)


UPLOAD_FOLDER = "uploads"

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)



# IMPORTANT: Same model used in predict.py

model = tf.keras.models.load_model(
    "ai_detector_model.keras"
)



@app.route("/")
def home():

    return render_template(
        "index.html"
    )



@app.route("/predict", methods=["POST"])
def predict():


    file = request.files["image"]


    filepath = os.path.join(

        UPLOAD_FOLDER,

        file.filename

    )


    file.save(filepath)



    # SAME preprocessing as predict.py

    img = image.load_img(

        filepath,

        target_size=(224,224)

    )


    img_array = image.img_to_array(img)


    img_array = np.expand_dims(

        img_array,

        axis=0

    )


    img_array = preprocess_input(

        img_array

    )



    prediction = model.predict(

        img_array,

        verbose=0

    )


    score = float(

        prediction[0][0]

    )


    print("====================")
    print("FLASK MODEL OUTPUT:",score)
    print("====================")



    if score < 0.5:


        result = "AI Generated Image"

        confidence = (1-score)*100

        color="red"



    else:


        result = "Real Image"

        confidence = score*100

        color="green"



    return render_template(

        "index.html",

        result=result,

        confidence=round(confidence,2),

        color=color,

        image=file.filename

    )




if __name__=="__main__":

    app.run(debug=True)