"""
agent_core.py — Research Idea Exploration Agent
================================================
Agen NLP yang membantu mahasiswa MENEMUKAN dan MENGEMBANGKAN ide penelitian.

Mode 1 · Cari Ide (dari minat/topik kasar, Bahasa Indonesia atau Inggris)
    1. Pemahaman input  : deteksi bahasa, terjemahan & ekspansi query (LLM Gemini)
    2. Retrieval        : ambil paper dari arXiv API
    3. Relevansi        : TF-IDF + cosine similarity terhadap topik
    4. Peta sub-topik   : clustering TF-IDF + K-Means
    5. Research gap     : ekstraksi kalimat limitation/challenge/future work (rule-based)
    6. Generasi ide     : LLM menyusun kandidat ide berdasarkan paper & gap (grounded)
    7. Per ide          : klasifikasi bidang (model terbaik: TF-IDF+LR / Word2Vec+BiLSTM),
                          kata kunci (TF-IDF), 5 paper referensi (cosine similarity)

Mode 2 · Analisis Ide (desain awal agen)
    ide -> preprocessing -> klasifikasi 8 bidang + top-3 -> kata kunci -> arXiv
        -> 5 paper teratas berdasarkan cosine similarity -> (opsional) masukan LLM

Dipakai bersama oleh notebook (Colab) dan aplikasi Streamlit.
"""
from __future__ import annotations

import json
import os
import re
import time
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import requests
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# =============================================================================
# 1. Label: 8 bidang penelitian (dataset Voice49/arXiv-Abstract-Label-20k)
# =============================================================================
FIELD_INFO: Dict[str, Dict[str, str]] = {
    "cs":      {"name": "Computer Science",                           "name_id": "Ilmu Komputer"},
    "econ":    {"name": "Economics",                                  "name_id": "Ekonomi"},
    "eess":    {"name": "Electrical Engineering and Systems Science", "name_id": "Teknik Elektro & Sistem"},
    "math":    {"name": "Mathematics",                                "name_id": "Matematika"},
    "physics": {"name": "Physics",                                    "name_id": "Fisika"},
    "q-bio":   {"name": "Quantitative Biology",                       "name_id": "Biologi Kuantitatif"},
    "q-fin":   {"name": "Quantitative Finance",                       "name_id": "Keuangan Kuantitatif"},
    "stat":    {"name": "Statistics",                                 "name_id": "Statistika"},
}
PHYSICS_ARCHIVES = {"astro-ph", "cond-mat", "gr-qc", "hep-ex", "hep-lat", "hep-ph", "hep-th",
                    "math-ph", "nlin", "nucl-ex", "nucl-th", "physics", "quant-ph"}


def normalize_label(label: str) -> str:
    """'cs.*' -> 'cs'."""
    return str(label).strip().replace(".*", "").split(".")[0]


def field_name(label: str) -> str:
    return FIELD_INFO.get(normalize_label(label), {}).get("name", label)


def arxiv_category_to_field(cat: str) -> str:
    archive = cat.split(".")[0]
    return "physics" if archive in PHYSICS_ARCHIVES else archive


# =============================================================================
# 2. Preprocessing
# =============================================================================
STOPWORDS = set(ENGLISH_STOP_WORDS) | {
    "paper", "propose", "proposed", "study", "research", "approach", "method", "methods",
    "result", "results", "using", "based", "use", "used", "new", "want", "build", "make",
    "idea", "ideas", "help", "develop", "developing", "show", "work", "also", "thesis",
    "project", "like", "et", "al", "chapter", "book", "article", "review", "literature",
    "survey", "overview", "study", "studies", "findings", "paper", "authors", "discusses",
}
_URL = re.compile(r"https?://\S+|www\.\S+")
_MATH = re.compile(r"\$[^$]*\$")
_NONALNUM = re.compile(r"[^a-z0-9\s\-]")
_SPACES = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Case folding; hapus URL, LaTeX, simbol, angka murni; normalisasi spasi."""
    text = str(text).lower()
    text = _URL.sub(" ", text)
    text = _MATH.sub(" ", text)
    text = _NONALNUM.sub(" ", text)
    text = re.sub(r"(?<!\w)-|-(?!\w)", " ", text)
    text = re.sub(r"\b\d+\b", " ", text)
    return _SPACES.sub(" ", text).strip()


def tokenize(text: str) -> List[str]:
    return [t for t in clean_text(text).split() if t not in STOPWORDS and len(t) > 1]


def preprocess(text: str) -> str:
    """Pipeline preprocessing yang sama untuk training & inference."""
    return " ".join(tokenize(text))


INDONESIAN_HINTS = {
    "yang", "dan", "untuk", "dengan", "pada", "saya", "ingin", "penelitian", "tentang",
    "terhadap", "dari", "di", "ke", "sistem", "analisis", "deteksi", "menggunakan", "berbasis",
    "pengaruh", "bagaimana", "membuat", "klasifikasi", "prediksi", "bahasa", "data", "aku",
    "mahasiswa", "tanaman", "penyakit", "pendidikan", "kesehatan", "sosial", "media", "berita",
}
_ID_STRONG = {"yang", "dan", "untuk", "dengan", "pada", "saya", "aku", "ingin", "tentang",
              "terhadap", "dari", "menggunakan", "berbasis", "penelitian", "bagaimana"}


def looks_indonesian(text: str) -> bool:
    words = set(clean_text(text).split())
    return len(words & _ID_STRONG) >= 1 and len(words & INDONESIAN_HINTS) >= 2


# =============================================================================
# 3. LLM (Gemini API, free tier) — pre-trained model untuk pemahaman & generasi
# =============================================================================
GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"


class GeminiLLM:
    """Klien Gemini minimal via REST (tanpa SDK). Model dipilih otomatis:
    model 'flash' stabil terbaru yang mendukung generateContent untuk API key ini.
    Bisa dipaksa dengan env GEMINI_MODEL."""

    _EXCLUDE = ("image", "tts", "audio", "live", "embedding", "vision", "learnlm", "gemma", "8b")
    read_timeout = 45

    def __init__(self, api_key: Optional[str], model: Optional[str] = None):
        self.api_key = (api_key or "").strip()
        self.model = model or None
        self.last_error: Optional[str] = None

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def _headers(self):
        return {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}

    def candidate_models(self) -> List[str]:
        """Daftar model Flash yang tersedia untuk key ini, urut prioritas:
        stabil > preview, lalu 'flash-lite' (paling cepat, kuota gratis terbesar)
        sebelum 'flash', versi terbaru dulu. Model yang terakhir berhasil ditaruh
        paling depan, tetapi model lain tetap dicoba bila ia gagal/timeout."""
        forced = os.environ.get("GEMINI_MODEL")
        if forced:
            return [forced]
        if getattr(self, "_candidates", None):
            if self.model in self._candidates:
                return [self.model] + [m for m in self._candidates if m != self.model]
            return self._candidates
        resp = requests.get(f"{GEMINI_BASE}/models", headers=self._headers(),
                            params={"pageSize": 200}, timeout=20)
        if resp.status_code >= 400:
            raise RuntimeError(f"Gagal membaca daftar model Gemini (HTTP {resp.status_code}): "
                               f"{_api_error(resp)}")
        cands = []
        for m in resp.json().get("models", []):
            name = m.get("name", "").replace("models/", "")
            if "generateContent" not in m.get("supportedGenerationMethods", []):
                continue
            if "flash" not in name or any(x in name for x in self._EXCLUDE):
                continue
            ver = re.search(r"gemini-(\d+(?:\.\d+)?)", name)
            ver = float(ver.group(1)) if ver else 0.0
            stable = not any(x in name for x in ("preview", "exp", "latest"))
            cands.append(((stable, "lite" in name, ver), name))
        self._candidates = [n for _, n in sorted(cands, reverse=True)][:4]
        if not self._candidates:
            raise RuntimeError("Tidak ada model Gemini Flash yang tersedia untuk API key ini.")
        return self._candidates

    def pick_model(self) -> str:
        return self.candidate_models()[0]

    def generate_json(self, prompt: str, temperature: float = 0.6, retries: int = 1) -> Dict:
        """Coba model satu per satu; model yang kuotanya habis / tidak tersedia dilewati."""
        body = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature,
                                 "responseMimeType": "application/json"},
        }
        errors, t_start = [], time.time()
        for model in self.candidate_models():
            if time.time() - t_start > 100:   # batas total agar UI tidak menunggu terlalu lama
                errors.append("batas waktu total LLM terlampaui")
                break
            url = f"{GEMINI_BASE}/models/{model}:generateContent"
            # Matikan / kecilkan mode "thinking" agar respons cepat
            b = json.loads(json.dumps(body))
            if "2.5" in model:
                b["generationConfig"]["thinkingConfig"] = {"thinkingBudget": 0 if "pro" not in model else 128}
            elif re.search(r"gemini-[3-9]", model):
                b["generationConfig"]["thinkingConfig"] = {"thinkingLevel": "minimal" if "lite" in model else "low"}
            for attempt in range(retries + 2):
                try:
                    resp = requests.post(url, headers=self._headers(), json=b, timeout=(10, self.read_timeout))
                except requests.RequestException as e:
                    errors.append(f"{model}: {e}")
                    break
                if resp.status_code == 400 and "thinkingConfig" in b["generationConfig"]:
                    b["generationConfig"].pop("thinkingConfig")   # model tidak mendukung -> ulangi tanpa
                    continue
                if resp.status_code in (500, 503) and attempt < retries:
                    time.sleep(4)
                    continue
                if resp.status_code >= 400:
                    errors.append(f"{model}: HTTP {resp.status_code} {_api_error(resp)}")
                    if resp.status_code in (401, 403) and "API key" in resp.text:
                        raise RuntimeError("API key Gemini tidak valid: " + _api_error(resp))
                    break                      # 404/429/400 -> coba model berikutnya
                try:
                    data = resp.json()
                    parts = data["candidates"][0]["content"].get("parts", [])
                    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                    result = _parse_json(text)
                except Exception as e:
                    errors.append(f"{model}: respons tidak valid ({e})")
                    break
                self.model = model             # model ini dicoba pertama kali berikutnya
                self.last_error = None
                return result
        self.last_error = " | ".join(errors)[-600:]
        raise RuntimeError("Semua model Gemini gagal → " + self.last_error)

    def check(self) -> str:
        """Diagnostik cepat: kembalikan nama model yang berhasil dipakai."""
        self.generate_json('Return JSON {"ok": true}', temperature=0)
        return self.model


def _api_error(resp) -> str:
    try:
        return resp.json().get("error", {}).get("message", resp.text)[:300]
    except Exception:
        return resp.text[:300]


def _parse_json(text: str) -> Dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if m:
            return json.loads(m.group(0))
        raise


# =============================================================================
# 4. arXiv API: retrieval & parsing
# =============================================================================
ARXIV_API = "https://export.arxiv.org/api/query"
ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV_NS = "{http://arxiv.org/schemas/atom}"
_last_arxiv_call = [0.0]
_arxiv_blocked_until = [0.0]   # circuit breaker: arXiv menolak IP server (HTTP 429/403)


class ArxivBlocked(RuntimeError):
    pass


def parse_arxiv_feed(xml_text: str) -> List[Dict]:
    root = ET.fromstring(xml_text)
    papers = []
    for e in root.findall(f"{ATOM}entry"):
        title = _SPACES.sub(" ", (e.findtext(f"{ATOM}title") or "")).strip()
        if not title or title.lower() == "error":
            continue
        link = e.findtext(f"{ATOM}id") or ""
        for l in e.findall(f"{ATOM}link"):
            if l.get("rel") == "alternate":
                link = l.get("href", link)
        prim = e.find(f"{ARXIV_NS}primary_category")
        cat = prim.get("term") if prim is not None else ""
        if not cat:
            cats = [c.get("term") for c in e.findall(f"{ATOM}category")]
            cat = cats[0] if cats else ""
        papers.append({
            "title": title,
            "authors": [a.findtext(f"{ATOM}name", "").strip() for a in e.findall(f"{ATOM}author")],
            "year": (e.findtext(f"{ATOM}published") or "")[:4],
            "category": cat,
            "field": arxiv_category_to_field(cat) if cat else "",
            "link": re.sub(r"v\d+$", "", link.replace("http://", "https://")),
            "abstract": _SPACES.sub(" ", (e.findtext(f"{ATOM}summary") or "")).strip(),
            "source": "arXiv",
        })
    return papers


def build_arxiv_query(terms: List[str], mode: str = "and") -> str:
    parts = []
    for t in terms:
        t = t.strip().replace('"', "")
        if t:
            parts.append(f'all:"{t}"' if " " in t else f"all:{t}")
    return (" AND " if mode == "and" else " OR ").join(parts)


def arxiv_request(search_query: str, max_results: int = 30, sort_by: str = "relevance") -> List[Dict]:
    """Satu request ke arXiv API (dengan jeda >= 3 detik antar request)."""
    if time.time() < _arxiv_blocked_until[0]:
        raise ArxivBlocked("arXiv sedang membatasi server ini (HTTP 429); dilewati sementara.")
    wait = 3.0 - (time.time() - _last_arxiv_call[0])
    if wait > 0:
        time.sleep(wait)
    params = {"search_query": search_query, "start": 0, "max_results": max_results,
              "sortBy": sort_by, "sortOrder": "descending"}
    headers = {"User-Agent": "ResearchIdeaExplorationAgent/2.0 (student project)"}
    resp = requests.get(ARXIV_API, params=params, headers=headers, timeout=(6, 15))
    _last_arxiv_call[0] = time.time()
    if resp.status_code in (429, 403):
        _arxiv_blocked_until[0] = time.time() + 15 * 60
        raise ArxivBlocked(f"arXiv menolak request (HTTP {resp.status_code}, rate limit IP server)")
    resp.raise_for_status()
    return parse_arxiv_feed(resp.text)


# ---- OpenAlex: sumber cadangan bila arXiv lambat/menolak (gratis, tanpa key) ----
OPENALEX_API = "https://api.openalex.org/works"
OPENALEX_FIELD_MAP = {
    "Computer Science": "cs", "Economics, Econometrics and Finance": "econ",
    "Engineering": "eess", "Mathematics": "math", "Physics and Astronomy": "physics",
    "Biochemistry, Genetics and Molecular Biology": "q-bio", "Neuroscience": "q-bio",
    "Agricultural and Biological Sciences": "q-bio", "Immunology and Microbiology": "q-bio",
}


def _inverted_to_text(inv: Optional[Dict]) -> str:
    if not inv:
        return ""
    pos = [(i, w) for w, idxs in inv.items() for i in idxs]
    return " ".join(w for _, w in sorted(pos))


def openalex_search(query: str, max_results: int = 25) -> List[Dict]:
    params = {"search": query, "per-page": min(max_results, 50), "filter": "has_abstract:true",
              "select": "id,doi,display_name,publication_year,authorships,primary_location,"
                        "primary_topic,abstract_inverted_index",
              "mailto": "research-idea-agent@example.com"}
    resp = requests.get(OPENALEX_API, params=params, timeout=(8, 20))
    resp.raise_for_status()
    papers = []
    for w in resp.json().get("results", []):
        title = _SPACES.sub(" ", w.get("display_name") or "").strip()
        abstract = _inverted_to_text(w.get("abstract_inverted_index"))
        if not title or not abstract:
            continue
        loc = w.get("primary_location") or {}
        link = w.get("doi") or loc.get("landing_page_url") or w.get("id", "")
        topic_field = ((w.get("primary_topic") or {}).get("field") or {}).get("display_name", "")
        papers.append({
            "title": title,
            "authors": [(a.get("author") or {}).get("display_name", "") for a in w.get("authorships", [])],
            "year": str(w.get("publication_year") or ""),
            "category": topic_field or "OpenAlex",
            "field": OPENALEX_FIELD_MAP.get(topic_field, ""),
            "link": link, "abstract": abstract, "source": "OpenAlex",
        })
    return papers


def search_papers(queries: List[str], per_query: int = 20, log=print) -> Tuple[List[Dict], str]:
    """arXiv dulu; bila gagal atau hasil < 8, lengkapi dengan OpenAlex."""
    papers = []
    try:
        papers = search_arxiv_multi(queries, per_query=per_query)
    except Exception as e:
        log(f"arXiv tidak dapat diakses ({str(e)[:100]}); beralih ke OpenAlex")
    if len(papers) < 8:
        seen = {p["link"] for p in papers}
        for q in queries:
            try:
                for p in openalex_search(q, per_query):
                    if p["link"] not in seen:
                        seen.add(p["link"]); papers.append(p)
            except Exception as e:
                log(f"OpenAlex gagal untuk '{q}': {str(e)[:120]}")
    srcs = {p.get("source", "arXiv") for p in papers}
    source = " + ".join(sorted(srcs)) if srcs else "-"
    return papers, source


def search_arxiv(keywords: List[str], max_results: int = 40) -> List[Dict]:
    """Mode analisis: AND 3 kata kunci teratas; bila < 10 hasil, OR 5 kata kunci."""
    found: Dict[str, Dict] = {}
    for mode, kws in (("and", keywords[:3]), ("or", keywords[:5])):
        if kws:
            for p in arxiv_request(build_arxiv_query(kws, mode), max_results):
                found.setdefault(p["link"], p)
        if len(found) >= 10:
            break
    return list(found.values())


def search_arxiv_multi(queries: List[str], per_query: int = 25, budget_s: float = 20) -> List[Dict]:
    """Mode cari ide: beberapa query (masing-masing frasa -> AND kata).
    Berhenti bila total waktu melewati budget_s (server arXiv sedang lambat)."""
    found: Dict[str, Dict] = {}
    t0 = time.time()
    for q in queries:
        if time.time() - t0 > budget_s:
            break
        words = list(dict.fromkeys(w for w in clean_text(q).split() if w not in STOPWORDS))
        if not words:
            continue
        for p in arxiv_request(build_arxiv_query(words, "and"), per_query):
            found.setdefault(p["link"], p)
    if len(found) < 10 and queries and time.time() - t0 < budget_s:   # fallback lebih longgar
        words = list(dict.fromkeys(w for q in queries for w in tokenize(q)))[:6]
        for p in arxiv_request(build_arxiv_query(words, "or"), 40):
            found.setdefault(p["link"], p)
    return list(found.values())


# =============================================================================
# 5. Ranking (TF-IDF + cosine), clustering, research-gap mining
# =============================================================================
def paper_doc(p: Dict) -> str:
    return preprocess(p["title"] + " " + p["title"] + " " + p["abstract"])  # judul dibobot 2x


def rank_papers(query: str, papers: List[Dict], top_n: Optional[int] = 5) -> List[Dict]:
    """Urutkan paper berdasarkan cosine similarity TF-IDF (query vs judul+abstrak)."""
    if not papers:
        return []
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    m = vec.fit_transform([preprocess(query)] + [paper_doc(p) for p in papers])
    sims = cosine_similarity(m[0], m[1:])[0]
    out = []
    for p, s in sorted(zip(papers, sims), key=lambda x: x[1], reverse=True)[:top_n]:
        q = dict(p)
        q["similarity"] = float(s)
        out.append(q)
    return out


def cluster_papers(papers: List[Dict], max_k: int = 4, seed: int = 42) -> List[Dict]:
    """Peta sub-topik: TF-IDF + K-Means; label cluster = term dengan bobot centroid tertinggi."""
    n = len(papers)
    if n < 8:
        return []
    k = max(2, min(max_k, n // 6))
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_df=0.6)
    try:
        X = vec.fit_transform([paper_doc(p) for p in papers])
    except ValueError:
        return []
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
    terms = vec.get_feature_names_out()
    clusters = []
    for c in range(k):
        idx = np.where(km.labels_ == c)[0]
        if len(idx) == 0:
            continue
        top_terms = []
        for t in terms[np.argsort(km.cluster_centers_[c])[::-1]]:
            if not any(set(t.split()) <= set(x.split()) or set(x.split()) <= set(t.split())
                       for x in top_terms):
                top_terms.append(t)
            if len(top_terms) == 4:
                break
        dists = np.asarray(X[idx] @ km.cluster_centers_[c]).ravel()
        rep = papers[idx[int(np.argmax(dists))]]
        years = [int(papers[i]["year"]) for i in idx if papers[i]["year"].isdigit()]
        clusters.append({"label": ", ".join(top_terms), "size": int(len(idx)),
                         "representative": rep["title"], "rep_link": rep["link"],
                         "median_year": int(np.median(years)) if years else None})
    return sorted(clusters, key=lambda c: c["size"], reverse=True)


GAP_CUES = re.compile(
    r"\b(however|limitation[s]?|limited|remain[s]? (?:an? )?(?:open|challeng\w*|unclear|"
    r"unexplored|unknown|difficult)|challeng(?:e|es|ing)|future (?:work|research|direction[s]?)|"
    r"open (?:problem|question|issue)[s]?|lack[s]?(?:ing)? of|little (?:attention|work|research)|"
    r"(?:has|have) not been|not yet|under-?explored|unexplored|insufficient|struggle[s]?|"
    r"fail[s]? to|bottleneck|gap[s]?|scarce|scarcity|low-resource|costly|expensive)\b", re.I)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
# Kalimat kontribusi ("this study proposes", "we present") bukan celah penelitian
CONTRIB_CUES = re.compile(
    r"\b(this (?:study|paper|work|chapter|article|research) (?:propose|present|introduce|develop|address)|"
    r"we (?:propose|present|introduce|develop|address)|to address (?:this|these)|in this (?:paper|study|work|chapter))",
    re.I)


def mine_research_gaps(topic: str, papers: List[Dict], top_k: int = 8) -> List[Dict]:
    """Ekstraksi kalimat yang menandakan celah penelitian (limitation, challenge,
    future work, lack of, ...). Skor = jumlah cue + relevansi kalimat ke topik."""
    rows = []
    for i, p in enumerate(papers):
        for s in _SENT_SPLIT.split(p["abstract"]):
            cues = GAP_CUES.findall(s)
            if cues and 8 <= len(s.split()) <= 60 and not CONTRIB_CUES.search(s):
                rows.append({"sentence": s.strip(), "cues": len(cues), "paper_idx": i,
                             "paper_title": p["title"], "link": p["link"], "year": p["year"]})
    if not rows:
        return []
    vec = TfidfVectorizer(sublinear_tf=True)
    m = vec.fit_transform([preprocess(topic)] + [preprocess(r["sentence"]) for r in rows])
    sims = cosine_similarity(m[0], m[1:])[0]
    for r, s in zip(rows, sims):
        r["score"] = float(s) + 0.15 * min(r["cues"], 3)
    out, seen_papers, seen_sents = [], set(), set()
    for r in sorted(rows, key=lambda r: r["score"], reverse=True):
        key = r["sentence"].lower()
        if r["paper_idx"] in seen_papers or key in seen_sents:   # 1 gap per paper, tanpa duplikat
            continue
        seen_papers.add(r["paper_idx"]); seen_sents.add(key)
        out.append(r)
        if len(out) >= top_k:
            break
    return out


def snippet(text: str, n: int = 300) -> str:
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + "…"


# =============================================================================
# 6. Prompt LLM
# =============================================================================
PROMPT_UNDERSTAND = """You help an Indonesian university student explore research topics.
Student input (may be Indonesian or English):
\"\"\"{text}\"\"\"

Return JSON with keys:
- "language": "id" or "en"
- "topic_en": faithful English rendering of the input as one clear sentence
- "search_queries": 3 short English search phrases (2-4 words each) for finding
  closely related papers on arXiv, from specific to broader. Use standard technical terms.
"""

PROMPT_IDEAS = """You are a research advisor for an undergraduate Informatics student in Indonesia.
Student's interest: "{topic}"
Constraints from the student: "{constraints}"
Level: {level}

Below are recent arXiv papers on this topic (numbered) and research-gap sentences
extracted from their abstracts.

PAPERS:
{papers}

RESEARCH GAPS (extracted):
{gaps}

SUB-TOPICS (clusters):
{clusters}

Propose {n} DISTINCT, concrete, feasible research ideas for this student.
Each idea must be grounded in the papers/gaps above (cite paper numbers), suitable
for the level and constraints, and preferably relevant to the Indonesian context
(e.g., Indonesian language data, local problems) when it makes sense.
Write descriptive fields in Bahasa Indonesia; keep "title_en" and "summary_en" in English.

Return JSON: {{"ideas": [{{
  "title_id": "judul penelitian (Bahasa Indonesia)",
  "title_en": "research title in English",
  "summary_en": "2 sentences in English: problem + method (used for classification & search)",
  "problem": "masalah yang diselesaikan",
  "gap": "celah penelitian yang diisi, merujuk paper",
  "based_on": [paper numbers],
  "method": "metode/pendekatan yang diusulkan",
  "data": "dataset atau sumber data yang realistis (sebutkan nama jika ada)",
  "novelty": "letak kebaruan",
  "difficulty": "Mudah | Sedang | Sulit",
  "first_steps": ["langkah 1", "langkah 2", "langkah 3"]
}}]}}
"""

PROMPT_FEEDBACK = """You are a research advisor for an undergraduate Informatics student in Indonesia.
Student's research idea: "{idea}"
Predicted field: {field}
Closest existing papers:
{papers}

Assess the idea against these papers. Write in Bahasa Indonesia. Return JSON:
{{"overlap": "seberapa mirip dengan paper yang ada (sebut nomor paper)",
  "strengths": ["..."], "weaknesses": ["..."],
  "suggestions": ["saran konkret agar lebih baru/layak"],
  "refined_title": "usulan judul yang lebih tajam (Bahasa Indonesia)"}}
"""


def _extract_ideas(data) -> List[Dict]:
    """Terima berbagai bentuk JSON dari LLM: {"ideas": [...]}, [...], atau {"x": [...]}."""
    if isinstance(data, dict):
        data = data.get("ideas") or next(
            (v for v in data.values() if isinstance(v, list) and v and isinstance(v[0], dict)), [data])
    if not isinstance(data, list):
        return []
    ideas = []
    for d in data:
        if isinstance(d, dict) and (d.get("title_id") or d.get("title_en")):
            if isinstance(d.get("first_steps"), str):
                d["first_steps"] = [d["first_steps"]]
            ideas.append(d)
    return ideas


def _papers_block(papers: List[Dict], n_chars: int = 350) -> str:
    return "\n".join(f"[{i}] {p['title']} ({p['year']}, {p['category']}): {snippet(p['abstract'], n_chars)}"
                     for i, p in enumerate(papers, 1))


# =============================================================================
# 7. Agen
# =============================================================================
class ResearchIdeaAgent:
    def __init__(self, artifacts_dir: str = "artifacts", gemini_api_key: Optional[str] = None,
                 tfidf_lr=None, config: Optional[Dict] = None):
        self.artifacts_dir = artifacts_dir
        cfg = os.path.join(artifacts_dir, "model_config.json")
        self.config = config if config is not None else (json.load(open(cfg)) if os.path.exists(cfg) else {})
        self.tfidf_lr = tfidf_lr or joblib.load(os.path.join(artifacts_dir, "tfidf_lr.joblib"))
        self.vectorizer = self.tfidf_lr.named_steps["tfidf"]
        self.model_name, self.bilstm = "tfidf_lr", None
        if self.config.get("best_model") == "bilstm":
            self._load_bilstm()
        self.llm = GeminiLLM(gemini_api_key or os.environ.get("GEMINI_API_KEY"))

    # ---------------------------------------------------------------- model
    def _load_bilstm(self):
        try:
            import pickle
            from tensorflow import keras
            self.bilstm = keras.models.load_model(os.path.join(self.artifacts_dir, "bilstm.keras"))
            with open(os.path.join(self.artifacts_dir, "bilstm_tokenizer.pickle"), "rb") as f:
                self.bilstm_tokenizer = pickle.load(f)
            self.bilstm_classes = self.config["bilstm_classes"]
            self.max_len = int(self.config.get("max_len", 200))
            self.model_name = "bilstm"
        except Exception as e:
            print(f"[agent] BiLSTM tidak dapat dimuat ({e}); fallback ke TF-IDF + LR.")
            self.bilstm, self.model_name = None, "tfidf_lr"

    @property
    def model_label(self) -> str:
        return "Word2Vec + BiLSTM" if self.model_name == "bilstm" else "TF-IDF + Logistic Regression"

    def classify(self, text: str) -> List[Tuple[str, float]]:
        """Probabilitas 8 bidang, urut menurun."""
        clean = preprocess(text)
        if self.model_name == "bilstm":
            from tensorflow.keras.preprocessing.sequence import pad_sequences
            x = pad_sequences(self.bilstm_tokenizer.texts_to_sequences([clean]),
                              maxlen=self.max_len, padding="post", truncating="post")
            probs, classes = self.bilstm.predict(x, verbose=0)[0], self.bilstm_classes
        else:
            probs, classes = self.tfidf_lr.predict_proba([clean])[0], list(self.tfidf_lr.classes_)
        order = np.argsort(probs)[::-1]
        return [(normalize_label(classes[i]), float(probs[i])) for i in order]

    def classify_summary(self, text: str) -> Dict:
        r = self.classify(text)
        return {"field": r[0][0], "field_name": field_name(r[0][0]), "confidence": r[0][1],
                "top3": [{"field": f, "field_name": field_name(f), "prob": p} for f, p in r[:3]]}

    def extract_keywords(self, text: str, k: int = 5) -> List[str]:
        """N-gram dengan bobot TF-IDF tertinggi (IDF dari 10k abstrak arXiv);
        bigram diutamakan dan menggantikan unigram penyusunnya."""
        v = self.vectorizer.transform([preprocess(text)])
        feats = self.vectorizer.get_feature_names_out()
        scored = sorted(((feats[i], v[0, i] * (1.15 if " " in feats[i] else 1.0))
                         for i in v.nonzero()[1]), key=lambda x: x[1], reverse=True)
        chosen: List[str] = []
        for term, _ in scored:
            words = set(term.split())
            if words <= {w for c in chosen for w in c.split()}:
                continue
            if len(words) > 1:
                chosen = [c for c in chosen if not (" " not in c and c in words)]
            chosen.append(term)
            if len(chosen) >= k:
                break
        for t in tokenize(text):                      # kata di luar vocabulary
            if len(chosen) >= max(2, min(k, 3)):
                break
            if t not in {w for c in chosen for w in c.split()}:
                chosen.append(t)
        return chosen[:k]

    # ------------------------------------------------------ pemahaman input
    def understand(self, text: str, expand: bool = True) -> Dict:
        """Deteksi bahasa + terjemahan + ekspansi query. LLM bila ada; fallback TF-IDF.
        expand=False: input berbahasa Inggris dipakai apa adanya (tanpa LLM)."""
        if self.llm.available and (expand or looks_indonesian(text)):
            try:
                r = self.llm.generate_json(PROMPT_UNDERSTAND.format(text=text), temperature=0.2)
                if isinstance(r, list):
                    r = r[0] if r and isinstance(r[0], dict) else {}
                qs = [q for q in r.get("search_queries", []) if isinstance(q, str) and q.strip()][:3]
                if r.get("topic_en") and qs:
                    return {"topic_en": r["topic_en"], "queries": qs,
                            "language": r.get("language", "en"), "source": "llm"}
            except Exception as e:
                self.llm.last_error = str(e)
        if looks_indonesian(text):
            if self.llm.available:
                raise ValueError("Gemini gagal dipanggil, sehingga input berbahasa Indonesia tidak bisa "
                                 f"diterjemahkan. Detail: {self.llm.last_error}")
            raise ValueError("Gemini API key belum terpasang. Input berbahasa Indonesia butuh key untuk "
                             "diterjemahkan; masukkan key atau tulis topik dalam bahasa Inggris.")
        kws = self.extract_keywords(text, k=5)
        queries = [" ".join(kws[:2]), " ".join(kws[2:4]) or kws[0], kws[0]]
        return {"topic_en": text, "queries": list(dict.fromkeys(q for q in queries if q)),
                "language": "en", "source": "tfidf"}

    # ------------------------------------------------- MODE 1: cari ide
    def explore(self, interest: str, n_ideas: int = 3, constraints: str = "-",
                level: str = "S1 (skripsi)", progress=None) -> Dict:
        t0 = time.time()
        timings, _last = {}, [t0]

        def step(msg, key=None):
            now = time.time()
            if key:
                timings[key] = round(now - _last[0], 1)
            _last[0] = now
            print(f"[agent] {msg} (+{now - t0:.1f}s)", flush=True)
            if progress:
                progress(msg)

        step("1/5 Memahami topik dan menyusun query pencarian…")
        u = self.understand(interest)
        topic = u["topic_en"]

        step(f"2/5 Mencari paper: {', '.join(u['queries'])}…", "understand")
        candidates, paper_source = search_papers(u["queries"], per_query=20, log=step)
        if not candidates:
            raise RuntimeError("Tidak ada paper yang berhasil diambil dari arXiv maupun OpenAlex. "
                               "Coba lagi beberapa saat lagi atau ubah topik.")
        ranked = rank_papers(topic, candidates, top_n=None)
        relevant = [p for p in ranked if p["similarity"] > 0][:40] or ranked[:40]

        step(f"3/5 Memetakan sub-topik dan celah penelitian dari {len(candidates)} paper ({paper_source})…", "search")
        clusters = cluster_papers(relevant)
        gaps = mine_research_gaps(topic, relevant[:30], top_k=8)
        years = [int(p["year"]) for p in relevant if p["year"].isdigit()]

        step("4/5 Menyusun kandidat ide penelitian dengan LLM…", "analysis")
        context = relevant[:12]
        ideas, idea_source, llm_error = [], "llm", None
        if self.llm.available and context:
            num_of = {p["link"]: i for i, p in enumerate(context, 1)}
            try:
                prompt = PROMPT_IDEAS.format(
                    topic=topic, constraints=constraints or "-", level=level, n=n_ideas,
                    papers=_papers_block(context),
                    gaps="\n".join(f"- (paper {num_of.get(g['link'], '?')}) {g['sentence']}"
                                   for g in gaps) or "-",
                    clusters="\n".join(f"- {c['label']} ({c['size']} papers)" for c in clusters) or "-")
                ideas = _extract_ideas(self.llm.generate_json(prompt, temperature=0.8))[:n_ideas]
            except Exception as e:
                llm_error = str(e)
        if not ideas:
            ideas, idea_source = self._template_ideas(topic, gaps, clusters, context, n_ideas), "template"

        step("5/5 Menentukan bidang dan memilih referensi untuk tiap ide…", "llm_ideas")
        for idea in ideas:
            text = idea.get("summary_en") or idea.get("title_en") or idea.get("title_id", "")
            idea["classification"] = self.classify_summary(text)
            idea["keywords"] = self.extract_keywords(text, k=5)
            refs = rank_papers(text, relevant, top_n=5)
            for p in refs:
                p["snippet"] = snippet(p["abstract"])
            idea["references"] = refs
            nums = []
            for n in idea.get("based_on") or []:
                try:
                    n = int(str(n).strip("[]# "))
                except ValueError:
                    continue
                if 1 <= n <= len(context) and n not in nums:
                    nums.append(n)
            idea["based_on_papers"] = [{"n": n, "title": context[n - 1]["title"],
                                        "link": context[n - 1]["link"]} for n in nums]

        step("Selesai", "classify_refs")
        return {
            "timings": timings, "paper_source": paper_source,
            "interest": interest, "topic_en": topic, "language": u["language"],
            "queries": u["queries"], "understand_source": u["source"],
            "n_candidates": len(candidates), "n_relevant": len(relevant),
            "year_range": (min(years), max(years)) if years else None,
            "clusters": clusters, "gaps": gaps, "ideas": ideas, "idea_source": idea_source,
            "llm_model": self.llm.model, "llm_error": llm_error or self.llm.last_error,
            "classifier": self.model_label, "elapsed": time.time() - t0,
        }

    def _template_ideas(self, topic, gaps, clusters, papers, n) -> List[Dict]:
        """Fallback tanpa LLM: ide disusun dari gap + sub-topik (ekstraktif)."""
        ideas = []
        for i, g in enumerate(gaps[:n]):
            sub = clusters[i % len(clusters)]["label"] if clusters else topic
            num = next((j + 1 for j, p in enumerate(papers) if p["link"] == g["link"]), None)
            ideas.append({
                "title_id": f"Mengatasi keterbatasan pada {sub}",
                "title_en": f"Addressing limitations in {sub}",
                "summary_en": f"{topic}. {g['sentence']}",
                "problem": g["sentence"],
                "gap": f"Diekstrak dari abstrak: “{g['sentence']}”",
                "based_on": [num] if num else [],
                "method": f"Kembangkan/bandingkan pendekatan pada sub-topik: {sub}.",
                "data": "Gunakan dataset yang dipakai paper rujukan, atau data lokal Indonesia.",
                "novelty": "Menargetkan keterbatasan yang disebutkan langsung oleh penulis paper.",
                "difficulty": "Sedang",
                "first_steps": ["Baca paper rujukan", "Reproduksi baseline", "Uji perbaikan pada data lokal"],
            })
        return ideas

    # ------------------------------------------------ MODE 2: analisis ide
    def analyze(self, idea: str, n_papers: int = 5, with_feedback: bool = True) -> Dict:
        t0 = time.time()
        u = self.understand(idea, expand=False)
        text = u["topic_en"]
        cls = self.classify(text)
        keywords = self.extract_keywords(text, k=5)
        error = None
        try:
            candidates = search_arxiv(keywords, max_results=40)
        except Exception as e:
            candidates, error = [], f"arXiv: {e}"
        if len(candidates) < 5:
            try:
                candidates += openalex_search(" ".join(keywords[:4]), 30)
                error = None if candidates else error
            except Exception as e:
                error = (error or "") + f" | OpenAlex: {e}"
        papers = rank_papers(text, candidates, top_n=n_papers)
        for p in papers:
            p["snippet"] = snippet(p["abstract"])
        feedback = None
        if with_feedback and self.llm.available and papers:
            try:
                feedback = self.llm.generate_json(PROMPT_FEEDBACK.format(
                    idea=text, field=field_name(cls[0][0]), papers=_papers_block(papers, 300)),
                    temperature=0.4)
                if isinstance(feedback, list):
                    feedback = feedback[0] if feedback and isinstance(feedback[0], dict) else None
            except Exception as e:
                self.llm.last_error = str(e)
        return {
            "idea": idea, "idea_en": text, "language": u["language"],
            "clean_text": preprocess(text),
            "field": cls[0][0], "field_name": field_name(cls[0][0]), "confidence": cls[0][1],
            "top3": [{"field": f, "field_name": field_name(f), "prob": p} for f, p in cls[:3]],
            "all_probs": cls, "keywords": keywords,
            "more_keywords": self.extract_keywords(text, k=10),
            "n_candidates": len(candidates), "papers": papers, "error": error,
            "feedback": feedback,
            "arxiv_search_url": "https://arxiv.org/search/?searchtype=all&query="
                                + "+".join(" ".join(keywords[:3]).split()),
            "classifier": self.model_label, "elapsed": time.time() - t0,
        }


# =============================================================================
# 8. Format teks (untuk demo notebook / CLI)
# =============================================================================
def _authors(p: Dict) -> str:
    a = p.get("authors", [])
    return ", ".join(a[:3]) + (" et al." if len(a) > 3 else "")


def format_explore(r: Dict) -> str:
    out = [f"Minat         : {r['interest']}",
           f"Topik (EN)    : {r['topic_en']}",
           f"Query arXiv   : {r['queries']}",
           f"Paper relevan : {r['n_relevant']} dari {r['n_candidates']} kandidat"
           + (f" (tahun {r['year_range'][0]}–{r['year_range'][1]})" if r["year_range"] else ""),
           "\n== Peta sub-topik =="]
    out += [f"- {c['label']}  ({c['size']} paper)" for c in r["clusters"]] or ["-"]
    out.append("\n== Research gap (diekstrak dari abstrak) ==")
    out += [f"- {g['sentence']}\n    ↳ {g['paper_title']} ({g['year']})" for g in r["gaps"][:5]] or ["-"]
    out.append(f"\n== Kandidat ide ({r['idea_source']}) ==")
    for i, d in enumerate(r["ideas"], 1):
        c = d["classification"]
        out += [f"\n[{i}] {d.get('title_id', '')}",
                f"    EN       : {d.get('title_en', '')}",
                f"    Masalah  : {d.get('problem', '')}",
                f"    Gap      : {d.get('gap', '')}",
                f"    Metode   : {d.get('method', '')}",
                f"    Data     : {d.get('data', '')}",
                f"    Kesulitan: {d.get('difficulty', '')}",
                f"    Bidang   : {c['field_name']} ({c['confidence']*100:.1f}%) | top-3: "
                + ", ".join(f"{t['field']} {t['prob']*100:.0f}%" for t in c["top3"]),
                f"    Keywords : {', '.join(d['keywords'])}",
                "    Referensi:"]
        out += [f"      - {p['title']} ({p['year']}) sim={p['similarity']:.3f} {p['link']}"
                for p in d["references"]]
    if r.get("llm_error"):
        out.append(f"\n[!] LLM: {r['llm_error']}")
    return "\n".join(out)


def format_analysis(r: Dict) -> str:
    out = [f"Ide      : {r['idea']}"]
    if r["idea_en"] != r["idea"]:
        out.append(f"Ide (EN) : {r['idea_en']}")
    out += [f"Model    : {r['classifier']}",
            f"Bidang   : {r['field_name']} ({r['field']}) — {r['confidence']*100:.1f}%",
            "Top-3    : " + " | ".join(f"{t['field']} {t['prob']*100:.1f}%" for t in r["top3"]),
            "Keywords : " + ", ".join(r["keywords"]),
            f"Kandidat : {r['n_candidates']} paper"]
    if r["error"]:
        out.append(f"[!] arXiv error: {r['error']}")
    for i, p in enumerate(r["papers"], 1):
        out += [f"\n[{i}] {p['title']}",
                f"    {_authors(p)} ({p['year']}) · {p['category']} · sim={p['similarity']:.3f}",
                f"    {p['link']}", f"    {p['snippet']}"]
    if r.get("feedback"):
        f = r["feedback"]
        out += ["\n== Masukan agen ==", f"Kemiripan : {f.get('overlap', '')}",
                "Saran     : " + " | ".join(f.get("suggestions", [])),
                f"Judul     : {f.get('refined_title', '')}"]
    return "\n".join(out)
