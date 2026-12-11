import pickle
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

from data_gen import DataGenerator, load_data
from model import build_model, masked_loss

batch_size = 64
epochs = 20
model_path = "data/vit_best.weights.h5"

captions, split, tokenizer, vocab_size, feats, name_to_row = load_data()

train_gen = DataGenerator(split["train"], captions, tokenizer, feats, name_to_row, batch_size, shuffle=True)
val_gen = DataGenerator(split["val"], captions, tokenizer, feats, name_to_row, batch_size, shuffle=False)
print("Train batches:", len(train_gen), "| Val batches:", len(val_gen))

model = build_model(vocab_size)
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=3e-4),
    loss=masked_loss,
)

checkpoint = ModelCheckpoint(model_path, monitor="val_loss", save_best_only=True,
                             save_weights_only=True, verbose=1)
early_stop = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)

model.fit(train_gen, validation_data=val_gen, epochs=epochs,
          callbacks=[checkpoint, early_stop])

print("Training finished. Best weights:", model_path)