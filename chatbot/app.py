
import numpy as np
import pickle
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import re


TOKENIZER_PATH = "tokenizer.pickle"
ENCODER_MODEL_PATH = "saved_model/encoder_model.h5"
DECODER_MODEL_PATH = "saved_model/decoder_model.h5"
MAX_SEQUENCE_LENGTH = 20  


with open(TOKENIZER_PATH, "rb") as f:
    tokenizer = pickle.load(f)


encoder_model = tf.keras.models.load_model(ENCODER_MODEL_PATH, compile=False)
decoder_model = tf.keras.models.load_model(DECODER_MODEL_PATH, compile=False)


def clean_text(text):
    text = text.lower()
    text = re.sub(r"i'm", "i am", text)
    text = re.sub(r"he's", "he is", text)
    text = re.sub(r"she's", "she is", text)
    text = re.sub(r"it's", "it is", text)
    text = re.sub(r"that's", "that is", text)
    text = re.sub(r"what's", "what is", text)
    text = re.sub(r"where's", "where is", text)
    text = re.sub(r"how's", "how is", text)
    text = re.sub(r"\'ll", " will", text)
    text = re.sub(r"\'ve", " have", text)
    text = re.sub(r"\'re", " are", text)
    text = re.sub(r"\'d", " would", text)
    text = re.sub(r"won't", "will not", text)
    text = re.sub(r"can't", "cannot", text)
    text = re.sub(r"n't", " not", text)
    text = re.sub(r"[-()\"#/@;:<>{}`+=~|.!?,]", "", text)
    return text

def decode_sequence(input_seq):
    
    states_value = encoder_model.predict(input_seq, verbose=0)
    

    target_seq = np.zeros((1, 1))
    target_seq[0, 0] = tokenizer.word_index['<start>']
    
    stop_condition = False
    decoded_sentence = ""
    
    while not stop_condition:
        output_tokens, h, c = decoder_model.predict([target_seq] + states_value, verbose=0)
        sampled_token_index = np.argmax(output_tokens[0, -1, :])
        sampled_word = tokenizer.index_word.get(sampled_token_index, "")
        
        if sampled_word == "<end>" or len(decoded_sentence.split()) > MAX_SEQUENCE_LENGTH:
            stop_condition = True
            break
        
        if sampled_word:
            decoded_sentence += " " + sampled_word
        
        
        target_seq = np.zeros((1, 1))
        target_seq[0, 0] = sampled_token_index
        states_value = [h, c]
    
    return decoded_sentence.strip()


if __name__ == "__main__":
    print("Chatbot is ready! Type 'quit' to exit.\n")
    while True:
        user_input = input("You: ")
        if user_input.lower() in ["quit", "exit"]:
            print("Chatbot: Goodbye!")
            break
        
        cleaned_input = clean_text(user_input)
        input_seq = tokenizer.texts_to_sequences([cleaned_input])
        input_seq = pad_sequences(input_seq, maxlen=MAX_SEQUENCE_LENGTH, padding="post")
        
        if len(input_seq[0]) == 0 or np.all(input_seq[0] == 0):
            print("Chatbot: I'm not familiar with those words.")
            continue
        
        response = decode_sequence(input_seq)
        if not response:
            response = "I'm not sure how to answer that."
        print(f"Chatbot: {response}")
