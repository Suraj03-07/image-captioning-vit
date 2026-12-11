import pickle
import numpy as np
import tensorflow as tf
import keras_hub
from tqdm import tqdm

image_dir = "data/flickr30k_images/"      # find se path check karna
captions_path = "data/captions_clean.pkl"
out_features = "data/vit_features.npy"
out_names = "data/vit_names.pkl"

limit = None          # test ke liye 64 kar sakte ho
batch_size = 64

captions = pickle.load(open(captions_path, "rb"))
image_names = list(captions.keys())
if limit is not None:
    image_names = image_names[:limit]
print("Images:", len(image_names))

vit = keras_hub.models.ViTBackbone.from_preset("vit_base_patch16_224_imagenet")
vit.trainable = False


def load_image(path):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, (224, 224))
    img = img / 255.0
    return img


paths = [image_dir + n for n in image_names]
ds = tf.data.Dataset.from_tensor_slices(paths)
ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

# bada array pehle se bana lete hain (float16)
all_feats = np.zeros((len(image_names), 49, 768), dtype=np.float16)

i = 0
for batch in tqdm(ds):
    out = vit(batch, training=False)              # (B, 197, 768)
    patches = out[:, 1:, :]                       # summary token hatao -> (B, 196, 768)
    grid = tf.reshape(patches, (-1, 14, 14, 768))
    pooled = tf.nn.avg_pool2d(grid, ksize=2, strides=2, padding="VALID")  # (B, 7, 7, 768)
    pooled = tf.reshape(pooled, (-1, 49, 768)).numpy()
    all_feats[i:i + len(pooled)] = pooled.astype(np.float16)
    i += len(pooled)

np.save(out_features, all_feats)
pickle.dump(image_names, open(out_names, "wb"))
print("Saved:", all_feats.shape)