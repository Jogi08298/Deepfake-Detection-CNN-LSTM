import numpy as np
from tensorflow.keras.models import load_model
from preprocess import load_data

model = load_model("../models/cnn_lstm_model.h5")

X, y = load_data("../dataset")

prediction = model.predict(X[:1])

if prediction[0][0] > 0.5:
    print("Fake Video")
else:
    print("Real Video")