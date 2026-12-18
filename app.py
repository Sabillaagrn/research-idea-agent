"""
Streamlit app — Research Idea Exploration Agent
Jalankan lokal :  streamlit run app.py
Butuh          :  folder artifacts/ (hasil notebook) + agent_core.py
"""
import json
import os
import time

import pandas as pd
import streamlit as st

from agent_core import FIELD_INFO, ResearchIdeaAgent

st.set_page_config(page_title="Research Idea Exploration Agent", page_icon="💡", layout="wide")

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

st.markdown("""
<style>
.badge {display:inline-block;padding:2px 10px;border-radius:999px;font-size:0.8rem;
        margin-right:6px;background:#eef2ff;color:#3730a3;border:1px solid #c7d2fe}
.badge.diff-Mudah {background:#ecfdf5;color:#065f46;border-color:#a7f3d0}
.badge.diff-Sedang {background:#fffbeb;color:#92400e;border-color:#fde68a}
.badge.diff-Sulit {background:#fef2f2;color:#991b1b;border-color:#fecaca}
.kw {display:inline-block;padding:1px 8px;margin:2px;border-radius:6px;background:#f1f5f9;
     font-family:monospace;font-size:0.85rem}
.small {color:#64748b;font-size:0.85rem}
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
    """Cache hasil (dibagi antar sesi) agar demo berikutnya instan."""
    return {}


@st.cache_data(show_spinner=False, ttl=3600)
def cached_analyze(_agent, key_flag, idea, n_papers, feedback):
    return _agent.analyze(idea, n_papers=n_papers, with_feedback=feedback)


if not os.path.exists(os.path.join(ARTIFACTS, "tfidf_lr.joblib")):
    st.error("Folder `artifacts/` belum ada. Jalankan notebook sampai bagian *Export Artefak*, "
             "lalu salin isi `streamlit_artifacts.zip` ke folder aplikasi ini.")
    st.stop()

cfg = json.load(open(os.path.join(ARTIFACTS, "model_config.json")))

# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Pengaturan")
    default_key = secret("GEMINI_API_KEY")
    if default_key:
        st.success("Gemini API key terpasang dari secrets.")
        api_key = default_key
    else:
        api_key = st.text_input("Gemini API key", type="password",
                                help="Gratis di aistudio.google.com/apikey. Tanpa key, agen tetap jalan "
                                     "dengan mode fallback (input bahasa Inggris, ide ekstraktif).")
    agent = load_agent(api_key.strip())
    st.caption(f"🧠 Klasifikator: **{agent.model_label}**")
    st.caption(f"🤖 LLM: **{'aktif' if agent.llm.available else 'nonaktif (fallback)'}**")

    st.divider()
    st.subheader("📊 Perbandingan model")
    m = pd.DataFrame(cfg.get("metrics", {})).T
    if not m.empty:
        cols = [c for c in ["accuracy", "f1_macro", "idea_set_acc"] if c in m.columns]
        st.dataframe(m[cols].astype(float).round(3), width="stretch")
        st.caption("Model terbaik dipakai agen: **"
                   + ("Word2Vec + BiLSTM" if cfg.get("best_model") == "bilstm" else "TF-IDF + LR") + "**")
    st.divider()
    st.caption("Data: arXiv-Abstract-Label-20k · Paper: arXiv API · LLM: Google Gemini")


# --------------------------------------------------------------------------- helpers
def authors(p):
    a = p.get("authors", [])
    return ", ".join(a[:3]) + (" et al." if len(a) > 3 else "")


def show_top3(top3):
    for t in top3:
        c1, c2 = st.columns([2, 5])
        c1.markdown(f"**{t['field_name']}** `{t['field']}`")
        c2.progress(min(max(t["prob"], 0.0), 1.0), text=f"{t['prob']*100:.1f}%")


def show_keywords(kws):
    st.markdown(" ".join(f"<span class='kw'>{k}</span>" for k in kws), unsafe_allow_html=True)


def show_paper(i, p):
    st.markdown(f"**{i}. [{p['title']}]({p['link']})**")
    st.markdown(f"<span class='small'>{authors(p)} · {p['year']} · `{p['category']}` · {p.get('source', 'arXiv')} · "
                f"kemiripan <b>{p['similarity']:.3f}</b></span>", unsafe_allow_html=True)
    st.caption(p.get("snippet", ""))


def explore_to_markdown(r):
    lines = [f"# Eksplorasi Ide Penelitian: {r['interest']}", "",
             f"Topik (EN): {r['topic_en']}  ", f"Query arXiv: {', '.join(r['queries'])}", "",
             "## Peta sub-topik"]
    lines += [f"- {c['label']} ({c['size']} paper) — contoh: {c['representative']}" for c in r["clusters"]]
    lines += ["", "## Research gap"]
    lines += [f"- {g['sentence']} — *{g['paper_title']}* ({g['link']})" for g in r["gaps"]]
    lines += ["", "## Kandidat ide"]
    for i, d in enumerate(r["ideas"], 1):
        c = d["classification"]
        lines += [f"### {i}. {d.get('title_id', '')}", f"*{d.get('title_en', '')}*", "",
                  f"- **Masalah:** {d.get('problem', '')}", f"- **Gap:** {d.get('gap', '')}",
                  f"- **Metode:** {d.get('method', '')}", f"- **Data:** {d.get('data', '')}",
                  f"- **Kebaruan:** {d.get('novelty', '')}", f"- **Kesulitan:** {d.get('difficulty', '')}",
                  f"- **Bidang:** {c['field_name']} ({c['confidence']*100:.1f}%)",
                  f"- **Kata kunci:** {', '.join(d['keywords'])}",
                  "- **Langkah awal:** " + "; ".join(d.get("first_steps", [])), "", "Referensi:"]
        lines += [f"  {j}. {p['title']} ({p['year']}) — {p['link']}" for j, p in enumerate(d["references"], 1)]
        lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- header
st.title("💡 Research Idea Exploration Agent")
st.markdown("Agen NLP yang membantu mahasiswa **menemukan ide penelitian**, memetakan **celah penelitian**, "
            "menentukan **bidang**, dan mencarikan **paper referensi** dari arXiv.")

tab1, tab2, tab3 = st.tabs(["💡 Cari Ide Penelitian", "🔎 Analisis Ide Saya", "ℹ️ Cara Kerja Agen"])

# --------------------------------------------------------------------------- TAB 1
with tab1:
    st.markdown("Tulis **minat atau topik kasar** (Bahasa Indonesia atau Inggris). Agen akan membaca paper "
                "terbaru, memetakan sub-topik, mencari celah penelitian, lalu mengusulkan ide konkret.")
    ex = st.selectbox("Contoh minat", ["— pilih contoh —"] + EXAMPLES_EXPLORE, key="ex1")
    interest = st.text_area("Minat / topik", value="" if ex.startswith("—") else ex, height=80,
                            placeholder="mis. deteksi hoaks pada berita berbahasa Indonesia")
    c1, c2, c3 = st.columns([3, 2, 1])
    constraints = c1.text_input("Kendala / preferensi (opsional)",
                                placeholder="mis. tanpa GPU besar, ingin pakai data publik")
    level = c2.selectbox("Jenjang", ["S1 (skripsi)", "S2 (tesis)", "Proyek mata kuliah"])
    n_ideas = c3.number_input("Jumlah ide", 2, 5, 3)

    if st.button("🚀 Cari ide", type="primary", disabled=not interest.strip()):
        ckey = ("explore", bool(api_key), interest.strip().lower(), int(n_ideas), constraints, level)
        cache = result_cache()
        if ckey in cache:
            st.session_state["explore"] = cache[ckey]
        else:
            with st.status("Agen sedang bekerja…", expanded=True) as status:
                t_start = time.time()

                def progress(msg):
                    status.update(label=msg)
                    st.write(f"`{time.time() - t_start:5.1f}s` {msg}")

                try:
                    res = agent.explore(interest.strip(), n_ideas=int(n_ideas),
                                        constraints=constraints or "-", level=level, progress=progress)
                    cache[ckey] = st.session_state["explore"] = res
                    status.update(label=f"Selesai dalam {res['elapsed']:.0f} detik ✔",
                                  state="complete", expanded=False)
                except Exception as e:
                    status.update(label="Gagal", state="error")
                    st.error(f"Terjadi kesalahan: {e}")

    r = st.session_state.get("explore")
    if r:
        st.divider()
        if r.get("language") == "id" or r["topic_en"] != r["interest"]:
            st.caption(f"🌐 Dipahami sebagai: *{r['topic_en']}*")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Paper relevan", r["n_relevant"])
        k2.metric("Rentang tahun", f"{r['year_range'][0]}–{r['year_range'][1]}" if r["year_range"] else "-")
        k3.metric("Sub-topik", len(r["clusters"]))
        k4.metric("Research gap", len(r["gaps"]))
        if r["idea_source"] == "template":
            st.warning("LLM tidak aktif/gagal, jadi ide disusun secara ekstraktif dari research gap. "
                       + (f"Detail: {r['llm_error']}" if r.get("llm_error") else ""))

        left, right = st.columns([1, 1])
        with left:
            st.subheader("🗺️ Peta sub-topik")
            for c in r["clusters"]:
                st.markdown(f"- **{c['label']}** · {c['size']} paper  \n"
                            f"  <span class='small'>contoh: <a href='{c['rep_link']}'>{c['representative']}</a></span>",
                            unsafe_allow_html=True)
            if not r["clusters"]:
                st.caption("Paper terlalu sedikit untuk dikelompokkan.")
        with right:
            st.subheader("🕳️ Research gap")
            for g in r["gaps"][:5]:
                st.markdown(f"> {g['sentence']}  \n<span class='small'>— <a href='{g['link']}'>"
                            f"{g['paper_title']}</a> ({g['year']})</span>", unsafe_allow_html=True)
            if not r["gaps"]:
                st.caption("Tidak ditemukan kalimat gap yang eksplisit.")

        st.subheader("✨ Kandidat ide penelitian")
        for i, d in enumerate(r["ideas"], 1):
            c = d["classification"]
            with st.container(border=True):
                st.markdown(f"### {i}. {d.get('title_id', '')}")
                st.markdown(f"<span class='badge'>{c['field_name']}</span>"
                            f"<span class='badge diff-{d.get('difficulty', 'Sedang')}'>Kesulitan: "
                            f"{d.get('difficulty', '-')}</span><span class='small'><i>{d.get('title_en', '')}</i></span>",
                            unsafe_allow_html=True)
                a, b = st.columns([3, 2])
                with a:
                    st.markdown(f"**Masalah.** {d.get('problem', '')}")
                    st.markdown(f"**Celah yang diisi.** {d.get('gap', '')}")
                    st.markdown(f"**Metode.** {d.get('method', '')}")
                    st.markdown(f"**Data.** {d.get('data', '')}")
                    st.markdown(f"**Kebaruan.** {d.get('novelty', '')}")
                    if d.get("first_steps"):
                        st.markdown("**Langkah awal.**\n" + "\n".join(f"1. {s}" for s in d["first_steps"]))
                with b:
                    st.markdown("**Bidang (top-3)**")
                    show_top3(c["top3"])
                    st.markdown("**Kata kunci**")
                    show_keywords(d["keywords"])
                    if d.get("based_on_papers"):
                        st.markdown("**Berdasarkan paper**")
                        for bp in d["based_on_papers"]:
                            st.markdown(f"<span class='small'>[{bp['n']}] <a href='{bp['link']}'>{bp['title']}</a></span>",
                                        unsafe_allow_html=True)
                with st.expander("📚 5 paper referensi (cosine similarity)"):
                    for j, p in enumerate(d["references"], 1):
                        show_paper(j, p)
        st.download_button("⬇️ Unduh hasil (Markdown)", explore_to_markdown(r),
                           file_name="ide_penelitian.md", mime="text/markdown")
        st.caption(f"⏱ {r['elapsed']:.1f} detik · sumber paper: {r.get('paper_source', 'arXiv')} · "
                   f"klasifikator: {r['classifier']}" + (f" · LLM: {r['llm_model']}" if r.get("llm_model") else ""))
        if r.get("timings"):
            st.caption("Rincian waktu: " + " · ".join(f"{k} {v}s" for k, v in r["timings"].items()))

# --------------------------------------------------------------------------- TAB 2
with tab2:
    st.markdown("Sudah punya ide? Agen akan **mengklasifikasikan bidangnya**, mengekstrak **kata kunci**, "
                "mencari **5 paper paling mirip**, dan memberi **masukan**.")
    ex2 = st.selectbox("Contoh ide", ["— pilih contoh —"] + EXAMPLES_ANALYZE, key="ex2")
    idea = st.text_area("Deskripsi ide penelitian", value="" if ex2.startswith("—") else ex2, height=100)
    c1, c2 = st.columns([1, 1])
    n_papers = c1.slider("Jumlah paper", 3, 10, 5)
    want_fb = c2.toggle("Minta masukan agen (LLM)", value=True, disabled=not agent.llm.available)

    if st.button("🔎 Analisis", type="primary", disabled=not idea.strip()):
        with st.spinner("Menganalisis ide & mencari paper di arXiv…"):
            try:
                st.session_state["analyze"] = cached_analyze(agent, bool(api_key), idea.strip(),
                                                             n_papers, bool(want_fb and agent.llm.available))
            except Exception as e:
                st.error(f"Terjadi kesalahan: {e}")

    a = st.session_state.get("analyze")
    if a:
        st.divider()
        if a["idea_en"] != a["idea"]:
            st.caption(f"🌐 Diterjemahkan: *{a['idea_en']}*")
        left, right = st.columns([2, 3])
        with left:
            st.metric("Bidang penelitian", a["field_name"], f"{a['confidence']*100:.1f}% yakin")
            st.markdown("**Tiga bidang teratas**")
            show_top3(a["top3"])
            st.markdown("**Kata kunci pencarian**")
            show_keywords(a["keywords"])
            with st.expander("Kata kunci tambahan & teks hasil preprocessing"):
                show_keywords(a["more_keywords"])
                st.code(a["clean_text"], language=None)
            st.markdown(f"[Cari manual di arXiv ↗]({a['arxiv_search_url']})")
        with right:
            st.markdown(f"**📚 {len(a['papers'])} paper teratas** dari {a['n_candidates']} kandidat")
            if a["error"]:
                st.error(f"arXiv API error: {a['error']}")
            for j, p in enumerate(a["papers"], 1):
                show_paper(j, p)
        fb = a.get("feedback")
        if fb:
            st.subheader("🧑‍🏫 Masukan agen")
            st.markdown(f"**Kemiripan dengan penelitian yang ada.** {fb.get('overlap', '')}")
            f1, f2, f3 = st.columns(3)
            f1.markdown("**Kekuatan**\n" + "\n".join(f"- {x}" for x in fb.get("strengths", [])))
            f2.markdown("**Kelemahan**\n" + "\n".join(f"- {x}" for x in fb.get("weaknesses", [])))
            f3.markdown("**Saran**\n" + "\n".join(f"- {x}" for x in fb.get("suggestions", [])))
            if fb.get("refined_title"):
                st.success(f"💡 Usulan judul: **{fb['refined_title']}**")
        st.caption(f"⏱ {a['elapsed']:.1f} detik · klasifikator: {a['classifier']}")

# --------------------------------------------------------------------------- TAB 3
with tab3:
    st.markdown("""
#### Alur agen
| Tahap | Teknik NLP |
|---|---|
| Pemahaman input | Deteksi bahasa, terjemahan & ekspansi query (LLM Gemini, *pre-trained*) |
| Retrieval | arXiv API |
| Relevansi & ranking paper | TF-IDF + cosine similarity (judul + abstrak) |
| Peta sub-topik | TF-IDF + K-Means clustering |
| Research gap | Ekstraksi kalimat berbasis aturan (*however, limitation, future work, lack of, …*) |
| Generasi ide | LLM, di-*grounding* pada paper & gap yang ditemukan |
| Klasifikasi bidang | **TF-IDF + Logistic Regression** vs **Word2Vec + BiLSTM**, model terbaik dipakai |
| Kata kunci | Bobot TF-IDF (IDF dari 10k abstrak arXiv) |
""")
    st.markdown("#### 8 bidang penelitian")
    st.dataframe(pd.DataFrame([{"kode": k, "bidang": v["name"], "Indonesia": v["name_id"]}
                               for k, v in FIELD_INFO.items()]), hide_index=True, width="stretch")
    if os.path.exists("model_comparison.png"):
        st.image("model_comparison.png", caption="Perbandingan model (dari notebook)")
