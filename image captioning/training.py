
import os
import numpy as np
import pickle
import json
from PIL import Image
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras.applications import InceptionV3
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.inception_v3 import preprocess_input
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, LSTM, Embedding, Dropout, add
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

class ImageCaptioningTrainer:
    def __init__(self):
        self.inception_model = None
        self.tokenizer = None
        self.max_length = 0
        self.vocab_size = 0
        self.model = None
        
    def setup_directories(self):
        
        dirs = ['models', 'data', 'logs']
        for d in dirs:
            os.makedirs(d, exist_ok=True)
        print(" Directories created")
    
    def download_sample_data(self):
        
        print("DATASET SETUP REQUIRED")
    
    def verify_dataset(self, image_dir, captions_file):
    
        if not os.path.exists(image_dir):
            print(f"Images directory not found: {image_dir}")
            return False
            
        if not os.path.exists(captions_file):
            print(f"Captions file not found: {captions_file}")
            return False
        
    
        image_count = len([f for f in os.listdir(image_dir) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        
        with open(captions_file, 'r') as f:
            caption_count = len(f.readlines())
        
        print(f"Found {image_count} images and {caption_count} captions")
        return image_count > 0 and caption_count > 0
    
    def setup_inception_encoder(self):
        
        print("Loading InceptionV3...")
        base_model = InceptionV3(weights='imagenet')
        self.inception_model = Model(inputs=base_model.input, 
                                   outputs=base_model.layers[-2].output)
        print("InceptionV3 encoder ready")
    
    def extract_features(self, image_dir, save_path='data/features.pkl'):
        
        if os.path.exists(save_path):
            print(f"Loading existing features from {save_path}")
            with open(save_path, 'rb') as f:
                return pickle.load(f)
        
        print("Extracting image features...")
        features = {}
        image_files = [f for f in os.listdir(image_dir) 
                      if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        for i, filename in enumerate(image_files):
            if i % 100 == 0:
                print(f"   Processed {i}/{len(image_files)} images")
            
            try:
                img_path = os.path.join(image_dir, filename)
                img_id = filename.split('.')[0]
                
                
                image = load_img(img_path, target_size=(299, 299))
                image = img_to_array(image)
                image = image.reshape((1, image.shape[0], image.shape[1], image.shape[2]))
                image = preprocess_input(image)
                
                feature = self.inception_model.predict(image, verbose=0)
                features[img_id] = feature
                
            except Exception as e:
                print(f"   Error processing {filename}: {e}")
        
        with open(save_path, 'wb') as f:
            pickle.dump(features, f)
        
        print(f"Features extracted and saved: {len(features)} images")
        return features
    
    def load_and_clean_captions(self, captions_file):
        print("Loading captions...")
        captions_dict = {}
        
        with open(captions_file, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) >= 2:
                    img_id = parts[0].split('#')[0]  
                    caption = parts[1].lower()
                    
                    caption = ''.join([char for char in caption 
                                     if char.isalnum() or char.isspace()])
                    caption = ' '.join(caption.split())
                    
                    caption = 'startseq ' + caption + ' endseq'
                    
                    if img_id not in captions_dict:
                        captions_dict[img_id] = []
                    captions_dict[img_id].append(caption)
        
        print(f"Loaded captions for {len(captions_dict)} images")
        return captions_dict
    
    def create_tokenizer(self, captions_dict):
        print("Creating tokenizer...")
        
        all_captions = []
        for captions in captions_dict.values():
            all_captions.extend(captions)
        
        self.tokenizer = Tokenizer()
        self.tokenizer.fit_on_texts(all_captions)
        self.vocab_size = len(self.tokenizer.word_index) + 1
        self.max_length = max(len(caption.split()) for caption in all_captions)
        
        print(f"Vocabulary size: {self.vocab_size}")
        print(f"Max caption length: {self.max_length}")
        
        with open('models/tokenizer.pkl', 'wb') as f:
            pickle.dump(self.tokenizer, f)
    
    def build_model(self):
        print("Building model architecture...")
        
        image_input = Input(shape=(2048,), name='image_features')
        image_dense = Dense(256, activation='relu')(image_input)
        
        text_input = Input(shape=(self.max_length,), name='text_input')
        text_embed = Embedding(self.vocab_size, 256, mask_zero=True)(text_input)
        text_dropout = Dropout(0.5)(text_embed)
        
        lstm = LSTM(256)(text_dropout)
        lstm_dropout = Dropout(0.5)(lstm)
        
        combined = add([image_dense, lstm_dropout])
        
        output = Dense(self.vocab_size, activation='softmax', name='output')(combined)
        
        self.model = Model(inputs=[image_input, text_input], outputs=output)
        
        
        self.model.compile(
            loss='categorical_crossentropy',
            optimizer='adam',
            metrics=['accuracy']
        )
        
        print("Model built successfully")
        self.model.summary()
    
    def prepare_training_data(self, features, captions_dict):
        print("Preparing training data...")
        
        X1, X2, y = [], [], []
        
        for img_id, captions in captions_dict.items():
            if img_id in features:
                for caption in captions:
                    seq = self.tokenizer.texts_to_sequences([caption])[0]
                    
                    for i in range(1, len(seq)):
                        in_seq = seq[:i]
                        out_word = seq[i]
                        
                        in_seq = pad_sequences([in_seq], maxlen=self.max_length)[0]
                        
                        out_word = tf.keras.utils.to_categorical([out_word], 
                                                               num_classes=self.vocab_size)[0]
                        
                        X1.append(features[img_id][0])  
                        X2.append(in_seq)              
                        y.append(out_word)              
        
        print(f" Training samples prepared: {len(X1)}")
        return np.array(X1), np.array(X2), np.array(y)
    
    def train_model(self, X1, X2, y, epochs=20, batch_size=32):
        print("Starting training...")
        
        checkpoint = ModelCheckpoint(
            'models/best_model.h5', 
            save_best_only=True, 
            monitor='val_loss',
            verbose=1
        )
        
        early_stop = EarlyStopping(
            monitor='val_loss', 
            patience=3, 
            restore_best_weights=True
        )
        
        
        history = self.model.fit(
            [X1, X2], y,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.2,
            callbacks=[checkpoint, early_stop],
            verbose=1
        )
        
        self.model.save('models/final_model.h5')
        
        config = {
            'vocab_size': self.vocab_size,
            'max_length': self.max_length
        }
        with open('models/config.json', 'w') as f:
            json.dump(config, f)
        
        print("Training completed!")
        return history
    
    def plot_training_history(self, history):
        """Plot training metrics"""
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.plot(history.history['loss'], label='Training Loss')
        plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        plt.subplot(1, 2, 2)
        plt.plot(history.history['accuracy'], label='Training Accuracy')
        plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
        plt.title('Model Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig('logs/training_history.png')
        plt.show()
    
    def test_model(self, test_image_path):
        """Test the trained model"""
        print(f"Testing model on: {test_image_path}")
        
        self.model = tf.keras.models.load_model('models/best_model.h5')
        
        with open('models/tokenizer.pkl', 'rb') as f:
            self.tokenizer = pickle.load(f)
            
        with open('models/config.json', 'r') as f:
            config = json.load(f)
            self.vocab_size = config['vocab_size']
            self.max_length = config['max_length']
        
        image = load_img(test_image_path, target_size=(299, 299))
        image = img_to_array(image)
        image = image.reshape((1, image.shape[0], image.shape[1], image.shape[2]))
        image = preprocess_input(image)
        feature = self.inception_model.predict(image, verbose=0)
        
        in_text = 'startseq'
        for i in range(self.max_length):
            sequence = self.tokenizer.texts_to_sequences([in_text])[0]
            sequence = pad_sequences([sequence], maxlen=self.max_length)
            
            pred = self.model.predict([feature, sequence], verbose=0)
            pred_idx = np.argmax(pred)
            
            word = None
            for w, idx in self.tokenizer.word_index.items():
                if idx == pred_idx:
                    word = w
                    break
            
            if word is None or word == 'endseq':
                break
                
            in_text += ' ' + word
        
        caption = in_text.replace('startseq ', '')
        print(f"Generated Caption: {caption}")
        return caption

def main():
    import sys
    
    trainer = ImageCaptioningTrainer()
    trainer.setup_directories()
    
    if len(sys.argv) < 2:
        trainer.download_sample_data()
        return
    
    command = sys.argv[1]
    
    if command == 'start':
        image_dir = 'Flicker8k_Dataset'  
        captions_file = 'Flickr8k.token.txt'  
        
        if not trainer.verify_dataset(image_dir, captions_file):
            print("Please set up your dataset first!")
            trainer.download_sample_data()
            return
        
        print("STARTING TRAINING PIPELINE")
        print("=" * 50)
        
        trainer.setup_inception_encoder()
        
        features = trainer.extract_features(image_dir)
        
        captions_dict = trainer.load_and_clean_captions(captions_file)
        
        trainer.create_tokenizer(captions_dict)
        
        trainer.build_model()
        
        X1, X2, y = trainer.prepare_training_data(features, captions_dict)
        
        history = trainer.train_model(X1, X2, y, epochs=10)  
        
        trainer.plot_training_history(history)
        
        print("TRAINING COMPLETE!")
        print("Files saved:")
    
    elif command == 'test':
        if len(sys.argv) < 3:
            print("Usage: python train.py test <image_path>")
            return
            
        test_image = sys.argv[2]
        trainer.setup_inception_encoder()
        trainer.test_model(test_image)
    
    else:
        print("Usage:")
        print("  python train.py start    # Start training")
        print("  python train.py test <image_path>  # Test model")

if __name__ == '__main__':
    main()

