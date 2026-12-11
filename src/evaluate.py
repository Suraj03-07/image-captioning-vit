import sys
import pickle
import numpy as np
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

from data_gen import load_data, max_len
from model import build_model

beam_width = 3
num_images = None          

captions, split, tokenizer, vocab_size, feats, name_to_row = load_data()

model = build_model(vocab_size)
model.load_weights("data/vit_best.weights.h5")

index_to_word = {i: w for w, i in tokenizer.word_index.items()}
start_id = tokenizer.word_index["startseq"]
end_id = tokenizer.word_index["endseq"]


def beam_caption(name, k=3):
    img = feats[name_to_row[name]].astype("float32")[None]      
    beams = [([start_id], 0.0)]
    for _ in range(max_len - 1):
        new = []
        for seq, score in beams:
            if seq[-1] == end_id:
                new.append((seq, score))
                continue
            pad = np.zeros((1, max_len), dtype="int32")
            pad[0, :len(seq)] = seq
            logits = model([img, pad], training=False).numpy()[0, len(seq) - 1]
            logp = logits - np.log(np.sum(np.exp(logits - logits.max()))) - logits.max()
            for wid in np.argsort(logp)[-k:]:
                new.append((seq + [int(wid)], score + float(logp[wid])))
        new.sort(key=lambda b: b[1], reverse=True)
        beams = new[:k]
        if all(b[0][-1] == end_id for b in beams):
            break
    words = [index_to_word.get(w) for w in beams[0][0]]
    return [w for w in words if w and w not in ("startseq", "endseq")]


test_images = split["test"]
if num_images:
    test_images = test_images[:num_images]
print("Images:", len(test_images))

actual, predicted = [], []
for i, name in enumerate(test_images):
    predicted.append(beam_caption(name, beam_width))
    refs = [c.replace("startseq", "").replace("endseq", "").split() for c in captions[name]]
    actual.append(refs)
    if (i + 1) % 100 == 0:
        print("done", i + 1)

smooth = SmoothingFunction().method1
print("BLEU-1:", corpus_bleu(actual, predicted, weights=(1, 0, 0, 0), smoothing_function=smooth))
print("BLEU-2:", corpus_bleu(actual, predicted, weights=(0.5, 0.5, 0, 0), smoothing_function=smooth))
print("BLEU-3:", corpus_bleu(actual, predicted, weights=(0.33, 0.33, 0.33, 0), smoothing_function=smooth))
print("BLEU-4:", corpus_bleu(actual, predicted, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth))

for n, p in list(zip(test_images, predicted))[:5]:
    print(n, "->", " ".join(p))