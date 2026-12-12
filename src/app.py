import io
import time
import base64
import numpy as np
import streamlit as st
from PIL import Image
from infer import Captioner

st.set_page_config(page_title="Gallery", page_icon="🖼️", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,600;0,800;1,500&family=DM+Sans:wght@400;500&family=DM+Mono:wght@400;500&display=swap');

.stApp { background:#16161a; font-family:'DM Sans', sans-serif; color:#f1ede4; }
[data-testid="stHeader"] { background:transparent; }
[data-testid="stSidebar"] { background:#26262c; }
[data-testid="stSidebar"] * { color:#f1ede4 !important; }

/* slider: bright thumb with a white ring, readable value */
[data-testid="stSidebar"] div[role="slider"] {
    background:#ff5a36 !important;
    border:3px solid #f1ede4 !important;
    box-shadow:0 0 0 4px rgba(255,90,54,.3);
}
[data-testid="stSidebar"] div[data-testid="stSliderThumbValue"] { color:#ff5a36 !important; font-weight:700; }

.hero { text-align:center; padding:1.4rem 0 .3rem; }
.hero .kicker { font-family:'DM Mono', monospace; font-size:.75rem; letter-spacing:.3em;
    text-transform:uppercase; color:#9c978a; }
.hero h1 { font-family:'Playfair Display', serif; font-weight:800; font-size:3.6rem;
    margin:.2rem 0 0; letter-spacing:-.02em; color:#f1ede4; }
.hero h1 i { color:#ff5a36; font-weight:500; }
.hero p { color:#b3aea1; margin-top:.3rem; }
.hint { text-align:center; color:#9c978a; font-size:.85rem; margin-top:-.3rem; }

/* framed artwork: thin frame, photo fills it */
.frame { background:#fbf8f1; padding:10px; border:1px solid #000;
    box-shadow:0 26px 50px -16px rgba(0,0,0,.8); width:100%; margin:.5rem 0; }
.frame .inner { border:1px solid #cfcabd; padding:4px; background:#fff; }
.frame img { width:100%; max-height:70vh; object-fit:contain; display:block; background:#fff; }

/* museum placard */
.placard { background:#fbf8f1; border:1px solid #000; padding:1.3rem 1.5rem; margin-top:1rem;
    box-shadow:0 16px 30px -14px rgba(0,0,0,.7); }
.placard .no { font-family:'DM Mono', monospace; font-size:.72rem; letter-spacing:.2em;
    text-transform:uppercase; color:#d9421c; }
.placard .title { font-family:'Playfair Display', serif; font-style:italic; font-weight:500;
    font-size:1.9rem; line-height:1.3; margin:.5rem 0 .8rem; color:#1c1c1a; }
.placard .meta { font-family:'DM Mono', monospace; font-size:.75rem; color:#7b7568;
    border-top:1px solid #dcd8cc; padding-top:.6rem; }
.alt { font-family:'Playfair Display', serif; font-style:italic; color:#e6e1d6;
    border-left:2px solid #ff5a36; padding:.15rem .8rem; margin:.5rem 0; }
.label { font-family:'DM Mono', monospace; font-size:.72rem; letter-spacing:.2em;
    text-transform:uppercase; color:#9c978a; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <div class="kicker">Vision Transformer &middot; Transformer Decoder</div>
  <h1>The Caption <i>Gallery</i></h1>
  <p>Hang a photograph on the wall. We'll write the label.</p>
</div>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading models (one time)...")
def get_captioner():
    return Captioner()


@st.cache_data(show_spinner=False)
def cached_feature(_cap, img_bytes, _rgb):
    return _cap.get_feature(_rgb)


def to_b64(img, max_w=900):
    img = img.copy()
    img.thumbnail((max_w, max_w))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode()


cap = get_captioner()

st.sidebar.markdown("## Settings")
beam_width = st.sidebar.slider("Beam width", 1, 5, 3, help="1 = greedy search, 3 = used in our evaluation")
show_alts = st.sidebar.checkbox("Show other readings", True)

_, mid, _ = st.columns([1, 2, 1])
with mid:
    uploaded = st.file_uploader("Upload", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
    st.markdown('<div class="hint">Works best on people, animals and street scenes.</div>',
                unsafe_allow_html=True)

if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    key = f"{uploaded.name}-{uploaded.size}"
    left, right = st.columns([1.1, 1], gap="large")

    # photo is drawn first, so it stays visible while the model runs
    with left:
        st.markdown(
            f'<div class="frame"><div class="inner">'
            f'<img src="data:image/jpeg;base64,{to_b64(image)}"/></div></div>',
            unsafe_allow_html=True)

    with right:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Write the label", use_container_width=True, type="primary"):
            with st.spinner("Looking closely..."):
                rgb = np.array(image)
                t0 = time.perf_counter()
                feature = cached_feature(cap, uploaded.getvalue(), rgb)
                t1 = time.perf_counter()
                results = cap.beam_search(feature, beam_width)
                t2 = time.perf_counter()
            st.session_state["res"] = dict(key=key, results=results, tf=t1 - t0,
                                           ts=t2 - t1, beam=beam_width)

        res = st.session_state.get("res")
        if res and res["key"] == key:
            best = res["results"][0][0]
            st.markdown(
                f'<div class="placard"><div class="no">Exhibit No. 001</div>'
                f'<div class="title">&ldquo;{best.capitalize()}.&rdquo;</div>'
                f'<div class="meta">features {res["tf"]:.2f}s &nbsp;|&nbsp; '
                f'search {res["ts"]:.2f}s &nbsp;|&nbsp; beam {res["beam"]}</div></div>',
                unsafe_allow_html=True)

            if show_alts and len(res["results"]) > 1:
                st.markdown('<br><span class="label">Other readings</span>', unsafe_allow_html=True)
                for text, _ in res["results"][1:]:
                    st.markdown(f'<div class="alt">{text.capitalize()}.</div>', unsafe_allow_html=True)

st.markdown("---")
st.caption("ViT-Base (frozen) + Transformer decoder | Flickr30k | TensorFlow + Streamlit")