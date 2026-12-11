import re
import pickle

CAPTION_FILE = "data/captions.txt"
OUTPUT_FILE = "data/captions_clean.pkl"


def clean_caption(text):
    text = text.lower()
    text = re.sub(r"[^a-z ]", " ", text)   
    text = re.sub(r"\s+", " ", text)       
    text = text.strip()
    return "startseq " + text + " endseq"


def load_captions(path):
    captions = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",", 2)       
            if len(parts) < 3:
                continue                    
            img, num, text = parts
            if img.strip() == "image_name": 
                continue
            img = img.strip()
            if img not in captions:
                captions[img] = []
            captions[img].append(clean_caption(text))
    return captions


if __name__ == "__main__":
    captions = load_captions(CAPTION_FILE)

    total = sum(len(v) for v in captions.values())
    print("Unique images:", len(captions))
    print("Total captions:", total)

    
    first_img = list(captions.keys())[0]
    print("\nExample image:", first_img)
    for c in captions[first_img]:
        print("  ", c)

    with open(OUTPUT_FILE, "wb") as f:
        pickle.dump(captions, f)
    print("\nSaved to", OUTPUT_FILE)