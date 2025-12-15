# main.py
import numpy as np

from tensorflow.keras.layers import (
    Input, Dense, Dropout, Embedding, LSTM,
    BatchNormalization, RepeatVector, Concatenate, Activation
)
from tensorflow.keras.models import Model

def build_model(vocab_size=3001, max_len=37):

    image_input = Input(shape=(4096,), name="image_features")
    x1 = Dropout(0.5)(image_input)
    x1 = Dense(64)(x1)
    x1 = BatchNormalization()(x1)
    x1 = Activation("relu")(x1)
    x1 = RepeatVector(max_len)(x1)

    text_input = Input(shape=(max_len,), name="text_input")
    x2 = Embedding(vocab_size, 100)(text_input)
    x2 = Dropout(0.5)(x2)
    x2 = LSTM(64, return_sequences=True)(x2)

    merged = Concatenate()([x1, x2])
    merged = Dropout(0.5)(merged)
    merged = Dense(256, activation="relu")(merged)
    merged = Dropout(0.5)(merged)

    output = Dense(vocab_size, activation="softmax")(merged)

    return Model(inputs=[image_input, text_input], outputs=output)
