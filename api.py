#!/usr/bin/env python
# coding: utf-8

# In[1]:


from fastapi import FastAPI, UploadFile, File
import tensorflow as tf
import numpy as np
from PIL import Image

app = FastAPI()
model = tf.keras.models.load_model("pneumonia_model")
IMG_SIZE = (224, 224)

def preprocess(image):
    image = image.convert("RGB")  # هنا الحل، بيتأكد إن الصورة دايما 3 قنوات
    image = image.resize(IMG_SIZE)
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image = Image.open(file.file)
    image = preprocess(image)
    prediction = model.predict(image)[0][0]
    result = "Pneumonia" if prediction > 0.95 else "Normal"
    return {
        "prediction": result,
        "probability": round(float(prediction), 4),
        "threshold_used": 0.95
    }


# In[ ]:




