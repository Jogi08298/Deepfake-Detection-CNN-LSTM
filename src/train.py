from preprocess import load_data
from model import build_model
from sklearn.model_selection import train_test_split

# Load dataset
X, y = load_data("../dataset")

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Build model
model = build_model()

# Train
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=10,
    batch_size=4
)

# Save model
model.save("../models/cnn_lstm_model.h5")

print("Model trained successfully!")