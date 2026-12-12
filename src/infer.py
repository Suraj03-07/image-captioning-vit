import pickle
import numpy as np
import tensorflow as tf
import keras_hub
from data_gen import max_len
from model import build_model

WEIGHTS_PATH = "data/vit_best.weights.h5"
TOKENIZER_PATH = "data/tokenizer.pkl"


class Captioner:
    def __init__(self):
        self.vit = keras_hub.models.ViTBackbone.from_preset("vit_base_patch16_224_imagenet")
        self.vit.trainable = False

        tok_data = pickle.load(open(TOKENIZER_PATH, "rb"))
        self.tokenizer = tok_data["tokenizer"]
        self.model = build_model(tok_data["vocab_size"])
        self.model.load_weights(WEIGHTS_PATH)

        self.index_to_word = {i: w for w, i in self.tokenizer.word_index.items()}
        self.start_id = self.tokenizer.word_index["startseq"]
        self.end_id = self.tokenizer.word_index["endseq"]

        vit, model = self.vit, self.model

        @tf.function(input_signature=[tf.TensorSpec([1, 224, 224, 3], tf.float32)])
        def _feature(img):
            out = vit(img, training=False)                       # (1, 197, 768)
            grid = tf.reshape(out[:, 1:, :], (-1, 14, 14, 768))
            pooled = tf.nn.avg_pool2d(grid, ksize=2, strides=2, padding="VALID")
            return tf.reshape(pooled, (1, 49, 768))

        @tf.function(input_signature=[
            tf.TensorSpec([None, 49, 768], tf.float32),
            tf.TensorSpec([None, max_len], tf.int32),
        ])
        def _step(feat, seq):
            return model([feat, seq], training=False)

        self._feature = _feature
        self._step = _step

        self.get_feature(np.zeros((224, 224, 3), dtype="uint8"))
        for n in (1, 3, 5):
            self._step(tf.zeros([n, 49, 768]), tf.zeros([n, max_len], tf.int32))

    def get_feature(self, rgb_array):
        
        img = tf.image.resize(rgb_array, (224, 224)) / 255.0
        return self._feature(tf.expand_dims(img, 0)).numpy()     # (1, 49, 768)

    def beam_search(self, feature, beam_width=3):
        beams = [([self.start_id], 0.0)]

        for _ in range(max_len - 1):
            active = [b for b in beams if b[0][-1] != self.end_id]
            if not active:
                break

            n = len(active)
            pad = np.zeros((n, max_len), dtype="int32")
            for j, (seq, _) in enumerate(active):
                pad[j, :len(seq)] = seq
            feats = np.repeat(feature, n, axis=0)
            logits = self._step(feats, pad).numpy()

            new = [b for b in beams if b[0][-1] == self.end_id]
            for j, (seq, score) in enumerate(active):
                lg = logits[j, len(seq) - 1]
                m = lg.max()
                logp = lg - m - np.log(np.sum(np.exp(lg - m)))
                for wid in np.argpartition(logp, -beam_width)[-beam_width:]:
                    new.append((seq + [int(wid)], score + float(logp[wid])))
            new.sort(key=lambda b: b[1], reverse=True)
            beams = new[:beam_width]

        results = []
        for seq, score in beams:
            words = [self.index_to_word.get(w) for w in seq]
            text = " ".join(w for w in words if w and w not in ("startseq", "endseq"))
            results.append((text, score))
        return results           