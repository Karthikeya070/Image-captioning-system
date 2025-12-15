# captioning.py

import numpy as np
import tensorflow as tf
import keras

# ------------------------------------------------------------
# VGG16 Feature Extractor (4096-D)
# ------------------------------------------------------------

vgg = tf.keras.applications.vgg16.VGG16(weights="imagenet")
feature_extractor = keras.models.Model(
    inputs=vgg.input,
    outputs=vgg.layers[-2].output      # FC2 layer → 4096-dim vector
)

def extract_feature(image_path):
    """Extract 4096-dim feature vector using VGG16."""
    image = keras.utils.load_img(image_path, target_size=(224, 224))
    arr = keras.utils.img_to_array(image)
    arr = np.expand_dims(arr, axis=0)
    arr = tf.keras.applications.vgg16.preprocess_input(arr)
    return feature_extractor.predict(arr, verbose=0)


# ------------------------------------------------------------
# Caption Generation (Greedy Search)
# ------------------------------------------------------------

def generate_caption(model, tokenizer, max_length, feature):
    caption = "<startseq>"

    for _ in range(max_length):
        seq = tokenizer.texts_to_sequences([caption])[0]
        seq = keras.utils.pad_sequences([seq], maxlen=max_length, padding="pre")

        y_pred = model.predict([feature, seq], verbose=0)
        y_pred = y_pred[0, -1, :]

        next_id = int(np.argmax(y_pred))
        next_word = tokenizer.index_word.get(next_id, "")

        caption += " " + next_word

        if next_word == "<endseq>":
            break

    return caption.replace("<startseq>", "").replace("<endseq>", "").strip()
