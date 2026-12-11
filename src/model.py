import tensorflow as tf
from tensorflow.keras import layers, Model

max_len = 40
d_model = 256
num_heads = 4
ff_dim = 512
num_blocks = 2
dropout = 0.1

class AddPosition(layers.Layer):
    def __init__(self, length, dim, **kwargs):
        super().__init__(**kwargs)
        self.length = length
        self.emb = layers.Embedding(length, dim)

    def call(self, x):
        return x + self.emb(tf.range(self.length))



class DecoderBlock(layers.Layer):
    def __init__(self):
        super().__init__()
        self.self_attn = layers.MultiHeadAttention(num_heads, d_model // num_heads, dropout=dropout)
        self.cross_attn = layers.MultiHeadAttention(num_heads, d_model // num_heads, dropout=dropout)
        self.ff = tf.keras.Sequential([
            layers.Dense(ff_dim, activation="relu"),
            layers.Dropout(dropout),
            layers.Dense(d_model),
        ])
        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)
        self.norm3 = layers.LayerNormalization(epsilon=1e-6)
        self.drop = layers.Dropout(dropout)

    def call(self, x, memory, training=False):
        # 1. masked self-attention (future words nahi dikhte)
        a = self.self_attn(x, x, use_causal_mask=True, training=training)
        x = self.norm1(x + self.drop(a, training=training))
        # 2. cross-attention: words image patches ko dekhte hain
        c = self.cross_attn(x, memory, training=training)
        x = self.norm2(x + self.drop(c, training=training))
        # 3. feed-forward
        f = self.ff(x, training=training)
        return self.norm3(x + self.drop(f, training=training))


def build_model(vocab_size):
    img_in = layers.Input(shape=(49, 768))
    txt_in = layers.Input(shape=(max_len,), dtype="int32")

    # image side
    m = layers.LayerNormalization()(img_in)
    m = layers.Dense(d_model)(m)
    m = AddPosition(49, d_model)(m)
    m = layers.Dropout(dropout)(m)

    # text side: embedding + position
    x = layers.Embedding(vocab_size, d_model)(txt_in)
    x = AddPosition(max_len, d_model)(x)
    x = layers.Dropout(dropout)(x)

    for _ in range(num_blocks):
        x = DecoderBlock()(x, m)

    out = layers.Dense(vocab_size)(x)      
    return Model([img_in, txt_in], out)


def masked_loss(y_true, y_pred):
    loss = tf.keras.losses.sparse_categorical_crossentropy(y_true, y_pred, from_logits=True)
    mask = tf.cast(y_true != 0, loss.dtype)      # padding ignore
    return tf.reduce_sum(loss * mask) / tf.reduce_sum(mask)


if __name__ == "__main__":
    model = build_model(6921)
    model.summary()