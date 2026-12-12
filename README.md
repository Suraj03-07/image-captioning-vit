# CaptionLens: Image Captioning with Vision Transformer and Transformer Decoder

An image captioning system built in TensorFlow/Keras. A frozen pretrained **Vision Transformer (ViT-Base)** encodes the image into patch features, and a **Transformer decoder** with cross-attention generates the caption word by word. The project also includes a CNN + LSTM baseline for comparison and a Streamlit web app for live demos.

## Highlights

- **ViT + Transformer** captioner trained on Flickr30k, with beam search decoding
- Outperforms the **CNN (InceptionV3) + LSTM** baseline on every BLEU metric, using an identical vocabulary and data split
- Cross-attention over 49 image tokens, so the decoder can focus on different regions for each word
- Interactive **Streamlit app** with batched beam search and a compiled model for fast inference

## Architecture

```
Image (224x224)
   -> ViT-Base (frozen, pretrained on ImageNet)
   -> 196 patch tokens -> 2x2 average pooling -> 49 tokens x 768
   -> Dense(256) + positional embedding            (image "memory")

Caption so far
   -> Embedding(256) + positional embedding
   -> [ masked self-attention -> cross-attention (image memory) -> feed-forward ] x 2
   -> Dense(vocab_size) -> next word
```

| Component | Setting |
|---|---|
| Image encoder | ViT-Base, patch 16, 224x224 (frozen) |
| Image tokens | 49 per image (7x7 pooled grid) |
| Decoder | 2 blocks, 4 heads, d_model 256, feed-forward 512 |
| Vocabulary | 6,921 words (words seen at least 5 times) |
| Max caption length | 40 tokens |
| Loss | Masked sparse categorical cross-entropy |
| Optimizer | Adam, learning rate 3e-4 |
| Decoding | Beam search (width 3) |

## Dataset

[Flickr30k](https://www.kaggle.com/datasets/eeshawn/flickr30k): about 31,800 images with 5 captions each.
Images are split 80/10/10 into train (25,426), validation (3,178) and test (3,179). The split uses a fixed seed (42), and the vocabulary is built from training captions only to avoid leakage.

## Results

BLEU scores with beam search (width 3), computed on the same held-out test images for both models:

| Model | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 |
|---|---|---|---|---|
| CNN (InceptionV3) + LSTM | 0.606 | 0.411 | 0.280 | 0.187 |
| **ViT + Transformer (ours)** | **0.672** | **0.488** | **0.354** | **0.250** |

Best validation loss: 3.01 (CNN + LSTM) vs 2.77 (ViT + Transformer).

*Evaluation protocol: scores are computed on the first 500 images of the held-out test split, using the same images for both models. The model was trained on the full training split.*

## Project Structure

```
.
├── src/
│   ├── preprocess.py    # clean captions, add startseq/endseq
│   ├── vocab.py         # train/val/test split, tokenizer
│   ├── features.py      # extract and pool ViT patch features
│   ├── data_gen.py      # data generator (teacher forcing)
│   ├── model.py         # Transformer decoder
│   ├── train.py         # training loop with checkpointing
│   ├── evaluate.py      # beam search + BLEU
│   ├── infer.py         # fast single-image inference
│   └── app.py           # Streamlit demo
├── .streamlit/config.toml
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/image-captioning-vit.git
cd image-captioning-vit
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

## Run the Demo

Large files are not stored in this repository. Download the trained weights and tokenizer from [YOUR_DRIVE_LINK] and place them like this:

```
data/
├── vit_best.weights.h5
└── tokenizer.pkl
```

Then, from the project root:

```bash
streamlit run src/app.py
```

The first launch downloads the ViT weights and warms up the model, so it takes a little longer. After that, captions are generated quickly.

## Reproduce Training

Feature extraction and training were run on a Google Colab T4 GPU.

1. Download Flickr30k and build the captions and tokenizer: `preprocess.py`, `vocab.py`
2. Extract ViT features (about 2.3 GB, float16): `python src/features.py`
3. Train: `python src/train.py` (about 70 seconds per epoch, early stopping on validation loss)
4. Evaluate: `python src/evaluate.py`

## Limitations

- The decoder is trained only on Flickr30k, which is mostly people, animals and street scenes. Landscapes, objects without people, and unusual scenes are out of distribution, so captions there can be fluent but wrong.
- Rare words are mapped to `unk`, so the model cannot produce them.
- The decoder is trained from scratch (about 5M parameters). A pretrained language decoder would generalize better.

## Future Work

- Use a pretrained decoder (GPT-2 style) or a model such as BLIP or GIT
- Train on larger datasets (MS COCO) for broader coverage
- Keep all 196 patch tokens instead of pooling to 49
- Add subword tokenization and extra metrics (METEOR, CIDEr)

## Tech Stack

TensorFlow / Keras, KerasHub (ViT), NLTK (BLEU), Streamlit, Google Colab

## Author

Suraj Tiwari
