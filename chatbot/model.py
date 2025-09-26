
import numpy as np
import pandas as pd
import pickle
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Embedding, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


VOCAB_SIZE = 10000
EMBEDDING_DIM = 256
LSTM_UNITS = 256
MAX_SEQUENCE_LENGTH = 20
OOV_TOKEN = "<oov>"

DATASET_PATH = "conversation_dataset.csv"
TOKENIZER_PATH = "tokenizer.pickle"
MODEL_DIR = "saved_model"


print("Loading dataset...")
df = pd.read_csv(DATASET_PATH)

input_texts = df["input"].astype(str).tolist()
target_texts = df["target"].astype(str).tolist()


target_texts = ["<start> " + txt + " <end>" for txt in target_texts]


print("Fitting tokenizer...")
all_texts = input_texts + target_texts
tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token=OOV_TOKEN, filters="")
tokenizer.fit_on_texts(all_texts)


with open(TOKENIZER_PATH, "wb") as handle:
    pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)


encoder_input_data = tokenizer.texts_to_sequences(input_texts)
decoder_input_data = tokenizer.texts_to_sequences(target_texts)

encoder_input_data = pad_sequences(encoder_input_data, maxlen=MAX_SEQUENCE_LENGTH, padding="post")
decoder_input_data = pad_sequences(decoder_input_data, maxlen=MAX_SEQUENCE_LENGTH + 2, padding="post")


decoder_target_data = np.zeros_like(decoder_input_data)
decoder_target_data[:, :-1] = decoder_input_data[:, 1:]

print("Shapes:")
print("Encoder:", encoder_input_data.shape)
print("Decoder input:", decoder_input_data.shape)
print("Decoder target:", decoder_target_data.shape)


print("Building seq2seq model...")


encoder_inputs = Input(shape=(None,))
enc_emb = Embedding(VOCAB_SIZE, EMBEDDING_DIM)(encoder_inputs)
encoder_lstm = LSTM(LSTM_UNITS, return_state=True)
encoder_outputs, state_h, state_c = encoder_lstm(enc_emb)
encoder_states = [state_h, state_c]

decoder_inputs = Input(shape=(None,))
dec_emb_layer = Embedding(VOCAB_SIZE, EMBEDDING_DIM)
dec_emb = dec_emb_layer(decoder_inputs)
decoder_lstm = LSTM(LSTM_UNITS, return_sequences=True, return_state=True)
decoder_outputs, _, _ = decoder_lstm(dec_emb, initial_state=encoder_states)
decoder_dense = Dense(VOCAB_SIZE, activation="softmax")
decoder_outputs = decoder_dense(decoder_outputs)


model = Model([encoder_inputs, decoder_inputs], decoder_outputs)

model.compile(optimizer="rmsprop", loss="sparse_categorical_crossentropy")
model.summary()


print("Training model...")
model.fit(
    [encoder_input_data, decoder_input_data],
    np.expand_dims(decoder_target_data, -1),
    batch_size=64,
    epochs=5,
    validation_split=0.1
)

print("Saving encoder and decoder models...")


encoder_model = Model(encoder_inputs, encoder_states)


decoder_state_input_h = Input(shape=(LSTM_UNITS,))
decoder_state_input_c = Input(shape=(LSTM_UNITS,))
decoder_states_inputs = [decoder_state_input_h, decoder_state_input_c]

dec_emb2 = dec_emb_layer(decoder_inputs)
decoder_outputs2, state_h2, state_c2 = decoder_lstm(
    dec_emb2, initial_state=decoder_states_inputs
)
decoder_states2 = [state_h2, state_c2]
decoder_outputs2 = decoder_dense(decoder_outputs2)

decoder_model = Model(
    [decoder_inputs] + decoder_states_inputs,
    [decoder_outputs2] + decoder_states2
)


import os
os.makedirs(MODEL_DIR, exist_ok=True)
encoder_model.save(os.path.join(MODEL_DIR, "encoder_model.h5"))
decoder_model.save(os.path.join(MODEL_DIR, "decoder_model.h5"))

print("Training complete. Models saved in", MODEL_DIR)
