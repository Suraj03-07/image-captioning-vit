import pickle
import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import Sequence

max_len = 40   # same as pehle project


def load_data():
    captions = pickle.load(open("data/captions_clean.pkl", "rb"))
    split = pickle.load(open("data/split.pkl", "rb"))
    tok_data = pickle.load(open("data/tokenizer.pkl", "rb"))
    names = pickle.load(open("data/vit_names.pkl", "rb"))
    # mmap: file RAM mein poori load nahi hoti, row by row disk se padhi jaati hai
    feats = np.load("data/vit_features.npy", mmap_mode="r")
    name_to_row = {n: i for i, n in enumerate(names)}
    return captions, split, tok_data["tokenizer"], tok_data["vocab_size"], feats, name_to_row


def make_pairs(image_list, captions):
    # har (image, caption) ka ek pair; bahut lambe captions skip
    pairs = []
    for name in image_list:
        for cap in captions[name]:
            pairs.append((name, cap))
    return pairs


class DataGenerator(Sequence):
    def __init__(self, image_list, captions, tokenizer, feats, name_to_row, batch_size=64, shuffle=True):
        self.pairs = make_pairs(image_list, captions)
        self.tokenizer = tokenizer
        self.feats = feats
        self.name_to_row = name_to_row
        self.batch_size = batch_size
        self.shuffle = shuffle

        # pehle hi saare captions ko numbers mein badal lo (ek baar)
        self.seqs = []
        self.rows = []
        for name, cap in self.pairs:
            seq = tokenizer.texts_to_sequences([cap])[0]
            if len(seq) > max_len:
                continue
            self.seqs.append(seq)
            self.rows.append(name_to_row[name])
        self.indices = np.arange(len(self.seqs))
        if self.shuffle:
            np.random.shuffle(self.indices)

    def __len__(self):
        return int(np.ceil(len(self.indices) / self.batch_size))

    def __getitem__(self, index):
        ids = self.indices[index * self.batch_size:(index + 1) * self.batch_size]

        # image features: (B, 49, 768)
        img = np.stack([self.feats[self.rows[i]] for i in ids]).astype("float32")

        # captions: max_len + 1 tak pad karo, phir input/target banao
        batch_seqs = [self.seqs[i] for i in ids]
        padded = pad_sequences(batch_seqs, maxlen=max_len + 1, padding="post")
        dec_in = padded[:, :-1]     # (B, 40)
        target = padded[:, 1:]      # (B, 40)

        return (img, dec_in), target

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)


if __name__ == "__main__":
    captions, split, tokenizer, vocab_size, feats, name_to_row = load_data()
    gen = DataGenerator(split["train"], captions, tokenizer, feats, name_to_row, batch_size=4)

    print("Batches per epoch:", len(gen))
    (img, dec_in), target = gen[0]
    print("img:", img.shape)
    print("dec_in:", dec_in.shape)
    print("target:", target.shape)
    print("dec_in[0]:", dec_in[0][:10])
    print("target[0]:", target[0][:10])