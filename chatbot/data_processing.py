
import pandas as pd
import re
import zipfile
import os
from nltk.tokenize import word_tokenize


import nltk
nltk.download('punkt')
nltk.download('punkt_tab')

class DataCollector:
    def __init__(self, zip_path="archive.zip", extract_dir="archive/cornell_movie_dialogs_corpus"):
        self.zip_path = zip_path
        self.extract_dir = extract_dir
        self.conversations = []

    def _extract_dataset(self):
        
        if not os.path.exists(self.extract_dir):
            print("Extracting dataset...")
            with zipfile.ZipFile(self.zip_path, 'r') as zip_ref:
                zip_ref.extractall(self.extract_dir)
            print("Extraction complete.")
        else:
            print("Dataset already extracted.")

    def collect_movie_scripts(self):
        
        self._extract_dataset()

        lines_file = os.path.join(self.extract_dir, "movie_lines.txt")
        convos_file = os.path.join(self.extract_dir, "movie_conversations.txt")

        
        id2line = {}
        with open(lines_file, 'r', encoding='iso-8859-1') as f:
            for line in f:
                parts = line.strip().split(" +++$+++ ")
                if len(parts) == 5:
                    id2line[parts[0]] = parts[4]

        
        movie_dialogues = []
        with open(convos_file, 'r', encoding='iso-8859-1') as f:
            for line in f:
                parts = line.strip().split(" +++$+++ ")
                if len(parts) == 4:
                    convo_ids = parts[3][1:-1].split(", ")
                    for i in range(len(convo_ids) - 1):
                        q = id2line.get(convo_ids[i].strip("'"), "")
                        a = id2line.get(convo_ids[i + 1].strip("'"), "")
                        if q and a:
                            movie_dialogues.append((q, a))

        self.conversations.extend(movie_dialogues)
        return movie_dialogues

    def preprocess_text(self, text):
        
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        tokens = word_tokenize(text)
        return ' '.join(tokens)

    def prepare_dataset(self):
        
        
        self.collect_movie_scripts()
        
        input_texts = []
        target_texts = []
        
        for input_text, target_text in self.conversations:
            input_processed = self.preprocess_text(input_text)
            target_processed = self.preprocess_text(target_text)
            
            
            input_texts.append(input_processed)
            target_texts.append(f"<start> {target_processed} <end>")
        
        df = pd.DataFrame({
            'input': input_texts,
            'target': target_texts
        })
        
        df.to_csv('conversation_dataset.csv', index=False)
        print(f"Dataset created with {len(df)} conversation pairs")
        
        return df


if __name__ == "__main__":
    collector = DataCollector()
    dataset = collector.prepare_dataset()
    print("Dataset sample:")
    print(dataset.head())
