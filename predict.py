import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
img_width, img_height = 128, 128
# Load the trained model
model = load_model('cnn_drug_addiction_classifier_simple.h5')

# Load and preprocess an image
img_path = r'D:\ai_facial_recognition\Donbosco drug\archive\test\Addicted\78.png'
img = image.load_img(img_path, target_size=(img_width, img_height))
img_array = image.img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Predict
prediction = model.predict(img_array)

print(prediction)
if prediction[0] > 0.5:

    print("Prediction: Addict",prediction[0])
else:
    print("Prediction: Non-Addict")
