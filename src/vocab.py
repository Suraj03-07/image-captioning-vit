import pickle
import random
from tensorflow.keras.preprocessing.text import Tokenizer

CAPTION_FILE = "data/captions_clean.pkl"
TOKENIZER_FILE = "data/tokenizer.pkl"
SPLIT_FILE = "data/split.pkl"

MIN_WORD_COUNT = 5   


def split_images(captions, seed=42):
    images = list(captions.keys())
    random.seed(seed)
    random.shuffle(images)

    n = len(images)
    train_end = int(0.8 * n)
    val_end = int(0.9 * n)

    train = images[:train_end]
    val = images[train_end:val_end]
    test = images[val_end:]
    return train, val, test


def get_all_captions(captions, image_list):
    all_caps = []
    for img in image_list:
        all_caps.extend(captions[img])
    return all_caps


def build_tokenizer(train_captions):
    # count words first
    word_count = {}
    for cap in train_captions:
        for word in cap.split():
            word_count[word] = word_count.get(word, 0) + 1

    
    keep_words = [w for w, c in word_count.items() if c >= MIN_WORD_COUNT]

    tokenizer = Tokenizer(oov_token="unk")
    tokenizer.fit_on_texts([" ".join(keep_words)])
    return tokenizer


def get_max_length(train_captions):
    return max(len(c.split()) for c in train_captions)


if __name__ == "__main__":
    captions = pickle.load(open(CAPTION_FILE, "rb"))

    train, val, test = split_images(captions)
    print("Train images:", len(train))
    print("Val images:  ", len(val))
    print("Test images: ", len(test))

    train_caps = get_all_captions(captions, train)
    print("Train captions:", len(train_caps))

    tokenizer = build_tokenizer(train_caps)
    vocab_size = len(tokenizer.word_index) + 1   
    max_len = get_max_length(train_caps)

    print("Vocabulary size:", vocab_size)
    print("Max caption length:", max_len)

    
    sample = train_caps[0]
    print("\nSample:", sample)
    print("Numbers:", tokenizer.texts_to_sequences([sample])[0])


    with open(TOKENIZER_FILE, "wb") as f:
        pickle.dump({"tokenizer": tokenizer, "max_len": max_len, "vocab_size": vocab_size}, f)
    with open(SPLIT_FILE, "wb") as f:
        pickle.dump({"train": train, "val": val, "test": test}, f)
    print("\nSaved tokenizer and split.")