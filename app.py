"""
Research Idea Exploration Agent — antarmuka Streamlit
Jalankan lokal :  streamlit run app.py
Butuh          :  folder artifacts/ (hasil notebook) + agent_core.py
"""
import html
import json
import os
import time

import pandas as pd
import streamlit as st

from agent_core import FIELD_INFO, ResearchIdeaAgent

st.set_page_config(page_title="Research Idea Exploration Agent", layout="wide")
esc = lambda x: html.escape(str(x or ""))

ARTIFACTS = "artifacts"
EXAMPLES_EXPLORE = [
    "deteksi hoaks pada berita berbahasa Indonesia",
    "NLP untuk membantu pembelajaran siswa",
    "computer vision untuk pertanian",
    "keamanan siber pada perangkat IoT",
    "large language models for code generation",
]
EXAMPLES_ANALYZE = [
    "I want to detect plant diseases from leaf images using convolutional neural networks on a mobile phone",
    "Sentiment analysis of Indonesian e-commerce product reviews using IndoBERT",
    "prediksi harga cabai di pasar tradisional dengan model deret waktu",
]

# --------------------------------------------------------------------------- style
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&display=swap');

:root {
  --ink: #1B2430; --muted: #5A6473; --rule: #D8DDE4; --paper: #F6F7F9;
  --surface: #FFFFFF; --accent: #1F5C57; --accent-soft: #E3EEEC;
}
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button,
.stApp [data-baseweb="select"] div, .stApp [data-baseweb="tab"], .stApp td, .stApp th {
  font-family: 'IBM Plex Sans', system-ui, -apple-system, 'Segoe UI', sans-serif;
}
.stApp { background: var(--paper); color: var(--ink); }
.block-container { max-width: 1180px; padding-top: 2.2rem; }
.stApp h1, .stApp h2, .stApp h3, .stApp h1 *, .stApp h2 *, .stApp h3 * {
  font-family: 'Source Serif 4', 'Noto Serif', Georgia, serif !important; color: var(--ink); letter-spacing: -0.01em; }
.stApp h1 { font-weight: 600 !important; font-size: 2.15rem !important; }
.stApp h2 { font-weight: 600 !important; font-size: 1.35rem !important; margin-top: 1.6rem !important; }
.mtable { width: 100%; border-collapse: collapse; font-size: 0.86rem; margin-bottom: 0.4rem; }
.mtable th { text-align: right; font-weight: 500; color: var(--muted); padding: 0.3rem 0 0.3rem 0.5rem;
             border-bottom: 1px solid var(--rule); }
.mtable th:first-child, .mtable td:first-child { text-align: left; padding-left: 0; }
.mtable td { text-align: right; padding: 0.35rem 0 0.35rem 0.5rem; border-bottom: 1px solid var(--rule);
             font-variant-numeric: tabular-nums; }
.mtable tr.best td { font-weight: 600; }

.lede { color: var(--muted); font-size: 1.02rem; max-width: 68ch; margin: -0.4rem 0 1.4rem; line-height: 1.55; }
.hint { color: var(--muted); font-size: 0.92rem; max-width: 72ch; margin-bottom: 0.6rem; }
.note { color: var(--muted); font-size: 0.85rem; }

/* tabs */
.stTabs [data-baseweb="tab-list"] { gap: 1.6rem; border-bottom: 1px solid var(--rule); }
.stTabs [data-baseweb="tab"] { padding: 0.4rem 0; font-weight: 500; color: var(--muted); }
.stTabs [aria-selected="true"] { color: var(--ink); }
.stTabs [data-baseweb="tab-highlight"] { background: var(--accent); }

/* buttons */
.stButton > button[kind="primary"], .stDownloadButton > button {
  background: var(--accent); border: 1px solid var(--accent); color: #fff; border-radius: 4px; font-weight: 500;
}
.stButton > button[kind="primary"]:hover { background: #174844; border-color: #174844; color: #fff; }
.stDownloadButton > button { background: transparent; color: var(--accent); }

/* summary strip */
.facts { display: flex; gap: 2.4rem; flex-wrap: wrap; border-top: 1px solid var(--rule);
         border-bottom: 1px solid var(--rule); padding: 0.9rem 0; margin: 0.8rem 0 0.4rem; }
.facts div { font-size: 0.85rem; color: var(--muted); }
.facts b { display: block; font-family: 'Source Serif 4', Georgia, serif; font-size: 1.45rem;
           font-weight: 600; color: var(--ink); }

/* sub-topics */
.topic { padding: 0.55rem 0; border-bottom: 1px solid var(--rule); }
.topic .name { font-weight: 500; }
.topic .bar { height: 4px; background: var(--rule); margin: 0.35rem 0 0.3rem; }
.topic .bar span { display: block; height: 4px; background: var(--accent); }
.topic a { color: var(--muted); font-size: 0.85rem; text-decoration: none; }
.topic a:hover { text-decoration: underline; }

/* research gaps */
.gap { border-left: 2px solid var(--accent); padding: 0.1rem 0 0.1rem 0.9rem; margin: 0 0 1rem; }
.gap p { margin: 0 0 0.25rem; line-height: 1.5; }
.gap a { color: var(--muted); font-size: 0.85rem; }

/* idea entry */
.idea { background: var(--surface); border: 1px solid var(--rule); border-radius: 6px;
        padding: 1.6rem 1.8rem 1.2rem; margin: 1.1rem 0 0.3rem; }
.idea .num { color: var(--accent); font-weight: 600; font-size: 0.9rem; }
.idea h3 { font-size: 1.45rem !important; font-weight: 600 !important; margin: 0.15rem 0 0.2rem !important;
           line-height: 1.3; padding: 0 !important; }
.idea .en { font-family: 'Source Serif 4', Georgia, serif; font-style: italic; color: var(--muted);
            margin-bottom: 1.1rem; }
.idea .grid { display: grid; grid-template-columns: minmax(0, 1.7fr) minmax(0, 1fr); gap: 2.2rem; }
.idea dl { display: grid; grid-template-columns: 7.5rem 1fr; gap: 0.55rem 1rem; margin: 0; }
.idea dt { color: var(--muted); font-size: 0.88rem; }
.idea dd { margin: 0; line-height: 1.5; }
.idea ol { margin: 0; padding-left: 1.1rem; }
.side h4 { font-size: 0.88rem; font-weight: 600; color: var(--muted); margin: 0 0 0.5rem; font-family: inherit; }
.side section { margin-bottom: 1.2rem; }
.prob { display: grid; grid-template-columns: 1fr 3.2rem; align-items: center; gap: 0.2rem 0.6rem;
        font-size: 0.9rem; margin-bottom: 0.45rem; }
.prob .bar { grid-column: 1 / span 2; height: 4px; background: var(--rule); }
.prob .bar span { display: block; height: 4px; background: var(--accent); }
.prob .pct { text-align: right; color: var(--muted); font-variant-numeric: tabular-nums; }
.level { display: inline-block; font-size: 0.85rem; padding: 0.1rem 0.55rem; border: 1px solid var(--rule);
         border-radius: 3px; color: var(--ink); background: var(--paper); }
.basis a { display: block; font-size: 0.88rem; color: var(--ink); margin-bottom: 0.35rem; line-height: 1.4; }

/* references */
.ref { padding: 0.7rem 0; border-bottom: 1px solid var(--rule); }
.ref:last-child { border-bottom: 0; }
.ref .t { font-family: 'Source Serif 4', Georgia, serif; font-size: 1.05rem; font-weight: 600;
          color: var(--ink); text-decoration: none; line-height: 1.35; }
.ref .t:hover { color: var(--accent); text-decoration: underline; }
.ref .meta { color: var(--muted); font-size: 0.86rem; margin: 0.2rem 0 0.3rem; }
.ref .score { color: var(--accent); font-weight: 600; font-variant-numeric: tabular-nums; }
.ref .abs { font-size: 0.9rem; line-height: 1.5; color: #3A4452; max-width: 82ch; }

/* field result (analysis tab) */
.verdict { border-top: 2px solid var(--ink); padding-top: 0.8rem; }
.verdict .lbl { color: var(--muted); font-size: 0.88rem; }
.verdict .val { font-family: 'Source Serif 4', Georgia, serif; font-size: 1.9rem; font-weight: 600; line-height: 1.2; }
.verdict .conf { color: var(--muted); font-size: 0.9rem; margin-bottom: 1rem; }
.kw { line-height: 1.7; }
.feedback { background: var(--surface); border: 1px solid var(--rule); border-radius: 6px; padding: 1.3rem 1.6rem; }
.feedback .cols { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1.6rem; }
.feedback h4 { font-size: 0.88rem; font-weight: 600; color: var(--muted); margin: 0 0 0.4rem; font-family: inherit; }
.feedback ul { padding-left: 1.1rem; margin: 0; }
.feedback li { margin-bottom: 0.3rem; line-height: 1.45; }
.feedback .title { font-family: 'Source Serif 4', Georgia, serif; font-size: 1.2rem; font-weight: 600; }

/* Streamlit menimpa ukuran & jenis huruf markdown; kunci untuk elemen kustom */
.stApp p, .stApp li, .stApp dd, .stApp dt, .stApp label, .stApp td, .stApp th {
  font-family: 'IBM Plex Sans', system-ui, -apple-system, 'Segoe UI', sans-serif !important; }
.stApp .note, .stApp p.note { font-size: 0.86rem !important; line-height: 1.5; }
.stApp .idea dd, .stApp .idea li, .stApp .feedback li, .stApp .feedback p { font-size: 0.97rem !important; line-height: 1.5; }
.stApp .idea ol, .stApp .feedback ul { padding-left: 1.15rem !important; margin: 0 !important; }
.stApp .idea li, .stApp .feedback li { margin: 0 0 0.25rem !important; padding: 0 !important; }
.stApp .side h4, .stApp .feedback h4 { padding: 0 !important; margin: 0 0 0.45rem !important; line-height: 1.3; }
.stApp .mtable, .stApp .mtable th, .stApp .mtable td { border-left: 0 !important; border-right: 0 !important; border-top: 0 !important; background: none !important; }

section[data-testid="stSidebar"] { background: #EEF1F4; border-right: 1px solid var(--rule); }
section[data-testid="stSidebar"] h3 { font-size: 1.05rem !important; }
@media (max-width: 760px) {
  .idea { padding: 1.1rem; }
  .idea .grid { grid-template-columns: 1fr; gap: 1rem; }
  .idea dl { grid-template-columns: 1fr; gap: 0.15rem; }
  .idea dd { margin-bottom: 0.5rem; }
  .feedback .cols { grid-template-columns: 1fr; gap: 0.8rem; }
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------------------------------- setup
def secret(name: str) -> str:
    try:
        return st.secrets.get(name, "") or os.environ.get(name, "")
    except Exception:
        return os.environ.get(name, "")


@st.cache_resource(show_spinner="Memuat model…")
def load_agent(api_key: str):
    return ResearchIdeaAgent(ARTIFACTS, gemini_api_key=api_key)


@st.cache_resource
def result_cache():
    """Hasil dibagi antar sesi agar pencarian topik yang sama langsung tampil."""
    return {}


if not os.path.exists(os.path.join(ARTIFACTS, "tfidf_lr.joblib")):
    st.error("Model belum ditemukan. Jalankan notebook sampai bagian Export Artefak, lalu salin isi "
             "streamlit_artifacts.zip (termasuk folder artifacts/) ke folder aplikasi ini.")
    st.stop()

cfg = json.load(open(os.path.join(ARTIFACTS, "model_config.json")))

# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### Pengaturan")
    default_key = secret("GEMINI_API_KEY")
    if default_key:
        api_key = default_key
        st.caption("Gemini API key terbaca dari secrets.")
    else:
        api_key = st.text_input("Gemini API key", type="password",
                                help="Buat gratis di aistudio.google.com/apikey. Tanpa key, input harus "
                                     "berbahasa Inggris dan ide disusun dari kalimat research gap.")
    agent = load_agent(api_key.strip())
    st.markdown(f"<p class='note'>Klasifikator: <b>{agent.model_label}</b><br>"
                f"Generasi ide: <b>{'Gemini' if agent.llm.available else 'ekstraktif (tanpa LLM)'}</b></p>",
                unsafe_allow_html=True)
    st.markdown("### Perbandingan model")
    metrics = cfg.get("metrics", {})
    if metrics:
        best_name = "Word2Vec + BiLSTM" if cfg.get("best_model") == "bilstm" else "TF-IDF + LR"
        rows = "".join(
            f"<tr class='{'best' if name == best_name else ''}'><td>{esc(name)}</td>"
            f"<td>{v.get('accuracy', 0):.3f}</td><td>{v.get('f1_macro', 0):.3f}</td></tr>"
            for name, v in metrics.items())
        st.markdown(f"<table class='mtable'><tr><th>Model</th><th>Akurasi</th><th>F1</th></tr>{rows}</table>"
                    f"<p class='note'>Diukur pada 10.000 abstrak test set (macro-F1). "
                    f"Model yang dipakai agen ditebalkan.</p>",
                    unsafe_allow_html=True)


# --------------------------------------------------------------------------- render helpers
def authors(p):
    a = [x for x in p.get("authors", []) if x]
    if not a:
        return "Penulis tidak tercantum"
    return a[0] + (" et al." if len(a) > 2 else f" & {a[1]}" if len(a) == 2 else "")


def prob_rows(top3):
    return "".join(
        f"<div class='prob'><span>{esc(t['field_name'])}</span><span class='pct'>{t['prob']*100:.1f}%</span>"
        f"<div class='bar'><span style='width:{max(t['prob']*100, 1):.1f}%'></span></div></div>"
        for t in top3)


def ref_html(p):
    src = p.get("source", "arXiv")
    cat = p.get("category", "")
    where = f"{src}, {cat}" if cat and cat != src else src
    return (f"<div class='ref'><a class='t' href='{esc(p['link'])}' target='_blank'>{esc(p['title'])}</a>"
            f"<div class='meta'>{esc(authors(p))} ({esc(p.get('year', ''))}). {esc(where)}. "
            f"Kemiripan <span class='score'>{p['similarity']:.3f}</span></div>"
            f"<div class='abs'>{esc(p.get('snippet', ''))}</div></div>")


def idea_html(i, d):
    c = d["classification"]
    rows = [("Masalah", d.get("problem")), ("Celah", d.get("gap")), ("Metode", d.get("method")),
            ("Data", d.get("data")), ("Kebaruan", d.get("novelty"))]
    dl = "".join(f"<dt>{k}</dt><dd>{esc(v)}</dd>" for k, v in rows if v)
    steps = d.get("first_steps") or []
    if steps:
        dl += "<dt>Langkah awal</dt><dd><ol>" + "".join(f"<li>{esc(s)}</li>" for s in steps) + "</ol></dd>"
    basis = "".join(f"<a href='{esc(b['link'])}' target='_blank'>[{b['n']}] {esc(b['title'])}</a>"
                    for b in d.get("based_on_papers", []))
    side = (f"<section><h4>Bidang penelitian</h4>{prob_rows(c['top3'])}</section>"
            f"<section><h4>Tingkat kesulitan</h4><span class='level'>{esc(d.get('difficulty', '-'))}</span></section>"
            f"<section><h4>Kata kunci</h4><div class='kw'>{esc(', '.join(d['keywords']))}</div></section>")
    if basis:
        side += f"<section class='basis'><h4>Berdasarkan paper</h4>{basis}</section>"
    return (f"<div class='idea'><div class='num'>Ide {i}</div><h3>{esc(d.get('title_id'))}</h3>"
            f"<div class='en'>{esc(d.get('title_en'))}</div>"
            f"<div class='grid'><dl>{dl}</dl><div class='side'>{side}</div></div></div>")


def explore_to_markdown(r):
    lines = [f"# Eksplorasi ide penelitian: {r['interest']}", "",
             f"Topik (EN): {r['topic_en']}  ", f"Query pencarian: {', '.join(r['queries'])}", "",
             "## Peta sub-topik"]
    lines += [f"- {c['label']} ({c['size']} paper), contoh: {c['representative']}" for c in r["clusters"]]
    lines += ["", "## Research gap"]
    lines += [f"- {g['sentence']} ({g['paper_title']}, {g['link']})" for g in r["gaps"]]
    lines += ["", "## Kandidat ide"]
    for i, d in enumerate(r["ideas"], 1):
        c = d["classification"]
        lines += [f"### {i}. {d.get('title_id', '')}", f"*{d.get('title_en', '')}*", "",
                  f"- Masalah: {d.get('problem', '')}", f"- Celah: {d.get('gap', '')}",
                  f"- Metode: {d.get('method', '')}", f"- Data: {d.get('data', '')}",
                  f"- Kebaruan: {d.get('novelty', '')}", f"- Kesulitan: {d.get('difficulty', '')}",
                  f"- Bidang: {c['field_name']} ({c['confidence']*100:.1f}%)",
                  f"- Kata kunci: {', '.join(d['keywords'])}",
                  "- Langkah awal: " + "; ".join(d.get("first_steps", [])), "", "Referensi:"]
        lines += [f"  {j}. {authors(p)} ({p['year']}). {p['title']}. {p['link']}"
                  for j, p in enumerate(d["references"], 1)]
        lines.append("")
    return "\n".join(lines)


def run_with_status(label, fn):
    with st.status(label, expanded=True) as status:
        t0 = time.time()

        def progress(msg):
            msg = msg.split(" ", 1)[1] if msg[:1].isdigit() else msg
            status.update(label=msg)
            st.markdown(f"<span class='note'>{time.time() - t0:4.0f} dtk</span>&nbsp;&nbsp;{esc(msg)}",
                        unsafe_allow_html=True)

        try:
            res = fn(progress)
            status.update(label=f"Selesai dalam {time.time() - t0:.0f} detik", state="complete", expanded=False)
            return res
        except Exception as e:
            status.update(label="Proses berhenti", state="error")
            st.error(str(e))
            return None


# --------------------------------------------------------------------------- header
st.title("Research Idea Exploration Agent")
st.markdown("<p class='lede'>Dari minat yang masih kabur menjadi ide penelitian yang bisa dikerjakan. "
            "Agen membaca paper terbaru, memetakan sub-topik dan celah penelitian, lalu mengusulkan ide "
            "lengkap dengan bidang, kata kunci, dan referensinya.</p>", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["Cari ide", "Analisis ide", "Cara kerja"])

# --------------------------------------------------------------------------- TAB 1
with tab1:
    st.markdown("<p class='hint'>Tulis minat atau topik kasar dalam Bahasa Indonesia atau Inggris.</p>",
                unsafe_allow_html=True)
    ex = st.selectbox("Contoh minat", ["Pilih contoh"] + EXAMPLES_EXPLORE, key="ex1",
                      label_visibility="collapsed")
    interest = st.text_area("Minat atau topik", value="" if ex == "Pilih contoh" else ex, height=80,
                            placeholder="Contoh: deteksi hoaks pada berita berbahasa Indonesia")
    c1, c2, c3 = st.columns([3, 2, 1])
    constraints = c1.text_input("Kendala atau preferensi (opsional)",
                                placeholder="Contoh: tanpa GPU besar, ingin memakai data publik")
    level = c2.selectbox("Jenjang", ["S1 (skripsi)", "S2 (tesis)", "Proyek mata kuliah"])
    n_ideas = c3.number_input("Jumlah ide", 2, 5, 3)

    if st.button("Cari ide penelitian", type="primary", disabled=not interest.strip()):
        ckey = ("explore", bool(api_key), interest.strip().lower(), int(n_ideas), constraints, level)
        cache = result_cache()
        if ckey in cache:
            st.session_state["explore"] = cache[ckey]
        else:
            res = run_with_status("Agen sedang bekerja", lambda p: agent.explore(
                interest.strip(), n_ideas=int(n_ideas), constraints=constraints or "-", level=level, progress=p))
            if res:
                cache[ckey] = st.session_state["explore"] = res

    r = st.session_state.get("explore")
    if r:
        if r["topic_en"].strip().lower() != r["interest"].strip().lower():
            st.markdown(f"<p class='note'>Dipahami sebagai: <i>{esc(r['topic_en'])}</i></p>",
                        unsafe_allow_html=True)
        yr = f"{r['year_range'][0]}–{r['year_range'][1]}" if r["year_range"] else "-"
        st.markdown(
            f"<div class='facts'><div><b>{r['n_relevant']}</b>paper relevan</div>"
            f"<div><b>{yr}</b>rentang tahun</div><div><b>{len(r['clusters'])}</b>sub-topik</div>"
            f"<div><b>{len(r['gaps'])}</b>celah penelitian</div>"
            f"<div><b>{esc(r.get('paper_source', 'arXiv'))}</b>sumber paper</div></div>",
            unsafe_allow_html=True)
        if r["idea_source"] == "template":
            st.warning("Gemini tidak merespons, jadi ide di bawah disusun langsung dari kalimat research gap. "
                       "Coba cari lagi beberapa saat lagi." + (f" Detail: {r['llm_error']}" if r.get("llm_error") else ""))

        left, right = st.columns([1, 1], gap="large")
        with left:
            st.markdown("## Peta sub-topik")
            biggest = max([c["size"] for c in r["clusters"]] or [1])
            st.markdown("".join(
                f"<div class='topic'><div class='name'>{esc(c['label'])}</div>"
                f"<div class='bar'><span style='width:{c['size'] / biggest * 100:.0f}%'></span></div>"
                f"<a href='{esc(c['rep_link'])}' target='_blank'>{c['size']} paper, contoh: "
                f"{esc(c['representative'])}</a></div>" for c in r["clusters"])
                or "<p class='note'>Paper terlalu sedikit untuk dikelompokkan.</p>", unsafe_allow_html=True)
        with right:
            st.markdown("## Celah penelitian")
            st.markdown("".join(
                f"<div class='gap'><p>{esc(g['sentence'])}</p><a href='{esc(g['link'])}' target='_blank'>"
                f"{esc(g['paper_title'])} ({esc(g['year'])})</a></div>" for g in r["gaps"][:4])
                or "<p class='note'>Tidak ada kalimat celah yang eksplisit di abstrak.</p>", unsafe_allow_html=True)

        st.markdown("## Kandidat ide penelitian")
        for i, d in enumerate(r["ideas"], 1):
            st.markdown(idea_html(i, d), unsafe_allow_html=True)
            with st.expander(f"Lima paper referensi untuk ide {i}"):
                st.markdown("".join(ref_html(p) for p in d["references"]), unsafe_allow_html=True)

        st.download_button("Unduh hasil (Markdown)", explore_to_markdown(r),
                           file_name="ide_penelitian.md", mime="text/markdown")
        st.markdown(f"<p class='note'>Selesai dalam {r['elapsed']:.1f} detik. Klasifikator {r['classifier']}"
                    + (f", LLM {r['llm_model']}" if r.get("llm_model") else "") + ".</p>", unsafe_allow_html=True)

# --------------------------------------------------------------------------- TAB 2
with tab2:
    st.markdown("<p class='hint'>Sudah punya ide? Agen menentukan bidangnya, mengekstrak kata kunci, "
                "mencari paper yang paling mirip, dan memberi masukan.</p>", unsafe_allow_html=True)
    ex2 = st.selectbox("Contoh ide", ["Pilih contoh"] + EXAMPLES_ANALYZE, key="ex2", label_visibility="collapsed")
    idea = st.text_area("Deskripsi ide penelitian", value="" if ex2 == "Pilih contoh" else ex2, height=100,
                        placeholder="Jelaskan masalah, data, dan metode dalam 1–3 kalimat")
    c1, c2 = st.columns([1, 1])
    n_papers = c1.slider("Jumlah paper", 3, 10, 5)
    want_fb = c2.toggle("Sertakan masukan dari Gemini", value=agent.llm.available,
                        disabled=not agent.llm.available)

    if st.button("Analisis ide", type="primary", disabled=not idea.strip()):
        ckey = ("analyze", bool(api_key), idea.strip().lower(), n_papers, bool(want_fb))
        cache = result_cache()
        if ckey in cache:
            st.session_state["analyze"] = cache[ckey]
        else:
            res = run_with_status("Menganalisis ide", lambda p: agent.analyze(
                idea.strip(), n_papers=n_papers, with_feedback=bool(want_fb and agent.llm.available)))
            if res:
                cache[ckey] = st.session_state["analyze"] = res

    a = st.session_state.get("analyze")
    if a:
        if a["idea_en"] != a["idea"]:
            st.markdown(f"<p class='note'>Diterjemahkan: <i>{esc(a['idea_en'])}</i></p>", unsafe_allow_html=True)
        left, right = st.columns([2, 3], gap="large")
        with left:
            st.markdown(
                f"<div class='verdict'><div class='lbl'>Bidang penelitian</div>"
                f"<div class='val'>{esc(a['field_name'])}</div>"
                f"<div class='conf'>Keyakinan model {a['confidence']*100:.1f}%</div>"
                f"<div class='side'><h4>Tiga bidang teratas</h4>{prob_rows(a['top3'])}"
                f"<h4 style='margin-top:1rem'>Kata kunci pencarian</h4><div class='kw'>{esc(', '.join(a['keywords']))}</div></div>"
                f"</div>", unsafe_allow_html=True)
            with st.expander("Kata kunci tambahan dan teks hasil preprocessing"):
                st.write(", ".join(a["more_keywords"]))
                st.code(a["clean_text"], language=None)
            st.markdown(f"<p class='note'><a href='{esc(a['arxiv_search_url'])}' target='_blank'>"
                        f"Buka pencarian ini di arXiv</a></p>", unsafe_allow_html=True)
        with right:
            st.markdown("## Paper paling mirip")
            st.markdown(f"<p class='note'>{len(a['papers'])} teratas dari {a['n_candidates']} kandidat, "
                        f"diurutkan dengan cosine similarity TF-IDF.</p>", unsafe_allow_html=True)
            if a["error"] and not a["papers"]:
                st.error(f"Pencarian paper gagal: {a['error']}")
            st.markdown("".join(ref_html(p) for p in a["papers"]), unsafe_allow_html=True)

        fb = a.get("feedback")
        if fb:
            lst = lambda xs: "<ul>" + "".join(f"<li>{esc(x)}</li>" for x in (xs or [])) + "</ul>"
            st.markdown("## Masukan")
            st.markdown(
                f"<div class='feedback'><p>{esc(fb.get('overlap', ''))}</p><div class='cols'>"
                f"<div><h4>Kekuatan</h4>{lst(fb.get('strengths'))}</div>"
                f"<div><h4>Kelemahan</h4>{lst(fb.get('weaknesses'))}</div>"
                f"<div><h4>Saran</h4>{lst(fb.get('suggestions'))}</div></div>"
                + (f"<p class='note' style='margin:0.4rem 0 0.1rem'>Usulan judul</p>"
                   f"<div class='title'>{esc(fb['refined_title'])}</div>" if fb.get("refined_title") else "")
                + "</div>", unsafe_allow_html=True)

# --------------------------------------------------------------------------- TAB 3
with tab3:
    st.markdown("## Alur agen")
    st.markdown("""
| Tahap | Teknik NLP |
|---|---|
| Memahami input | Deteksi bahasa, terjemahan, dan perluasan query dengan Gemini (pre-trained LLM) |
| Mengambil paper | arXiv API, dengan OpenAlex sebagai cadangan |
| Mengurutkan paper | TF-IDF dan cosine similarity antara ide dan judul + abstrak |
| Memetakan sub-topik | TF-IDF dan K-Means clustering |
| Menemukan celah penelitian | Ekstraksi kalimat berbasis aturan (however, limitation, future work, lack of, …) |
| Menyusun ide | Gemini, berdasarkan paper dan celah yang ditemukan |
| Menentukan bidang | TF-IDF + Logistic Regression dibandingkan dengan Word2Vec + BiLSTM; model terbaik dipakai |
| Mengekstrak kata kunci | Bobot TF-IDF dengan IDF dari 10.000 abstrak arXiv |
""")
    st.markdown("## Delapan bidang penelitian")
    st.dataframe(pd.DataFrame([{"Kode": k, "Bidang": v["name"], "Bahasa Indonesia": v["name_id"]}
                               for k, v in FIELD_INFO.items()]), hide_index=True, width="stretch")
    if os.path.exists("model_comparison.png"):
        st.markdown("## Perbandingan model")
        st.image("model_comparison.png")
