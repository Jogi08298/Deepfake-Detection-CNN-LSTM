from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout,
    TimeDistributed,
    LSTM
)

def build_model():
    model = Sequential()

    model.add(TimeDistributed(
        Conv2D(32, (3, 3), activation='relu'),
        input_shape=(20, 64, 64, 3)
    ))

    model.add(TimeDistributed(MaxPooling2D(2, 2)))

    model.add(TimeDistributed(
        Conv2D(64, (3, 3), activation='relu')
    ))

    model.add(TimeDistributed(MaxPooling2D(2, 2)))

    model.add(TimeDistributed(Flatten()))

    model.add(LSTM(64))

    model.add(Dropout(0.5))

    model.add(Dense(32, activation='relu'))

    model.add(Dense(1, activation='sigmoid'))

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model