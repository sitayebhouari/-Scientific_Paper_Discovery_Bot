# ============================================================
# 🔬 باحث الأوراق العلمية بالعربية
# Arabic Scientific Paper Discovery Chatbot
# Built on: Groq (Llama-3.3-70B) + arXiv API + FAISS + Gradio
# ============================================================

import os
import re
import requests
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta

import numpy as np
import faiss
import gradio as gr
from sentence_transformers import SentenceTransformer
from groq import Groq

# ============================================================
# GROQ CLIENT
# ============================================================
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
groq_client = Groq(api_key=GROQ_API_KEY)

# ============================================================
# EMBEDDER
# ============================================================
print("⏳ Loading embedder...")
embedder = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
_ = embedder.encode(["warmup"])
print("✅ Embedder ready!")

# ============================================================
# GLOBAL STATE
# ============================================================
PAPERS = []
FAISS_INDEX = None

# ============================================================
# arXiv CATEGORIES
# ============================================================
CATEGORIES = {
    "🌐 الكل / All":                    "",
    "📊 الاقتصاد / Economics":          "econ",
    "💰 المالية الكمية / Quant Finance": "q-fin",
    "🤖 الذكاء الاصطناعي / AI":         "cs.AI",
    "🧠 تعلم الآلة / ML":               "cs.LG",
    "💬 معالجة اللغة / NLP":            "cs.CL",
    "📈 الإحصاء / Statistics":          "stat",
    "🔬 علم الأحياء الكمي / Bio":       "q-bio",
    "⚛️ الفيزياء / Physics":            "physics",
    "📐 الرياضيات / Math":              "math",
    "💻 علوم الحاسوب / CS":             "cs",
}

# ============================================================
# ARXIV FETCH
# ============================================================
def fetch_arxiv_papers(query: str, category: str, max_results: int = 20, days_back: int = 7) -> list:
    """Fetch latest papers from arXiv API — free, no key needed."""
    base_url = "http://export.arxiv.org/api/query"

    parts = []
    if query.strip():
        parts.append(f"all:{query.strip()}")
    if category.strip():
        parts.append(f"cat:{category.strip()}")

    search_query = " AND ".join(parts) if parts else "all:machine learning"

    params = {
        "search_query": search_query,
        "start": 0,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }

    try:
        resp = requests.get(base_url, params=params, timeout=30)
        resp.raise_for_status()
    except Exception as e:
        print(f"arXiv fetch error: {e}")
        return []

    ns_atom  = "http://www.w3.org/2005/Atom"
    ns_arxiv = "http://arxiv.org/schemas/atom"
    root = ET.fromstring(resp.content)

    cutoff = datetime.now() - timedelta(days=days_back)
    papers = []

    for entry in root.findall(f"{{{ns_atom}}}entry"):
        try:
            paper_id  = entry.find(f"{{{ns_atom}}}id").text.split("/abs/")[-1].strip()
            title     = entry.find(f"{{{ns_atom}}}title").text.strip().replace("\n", " ")
            abstract  = entry.find(f"{{{ns_atom}}}summary").text.strip().replace("\n", " ")
            published = entry.find(f"{{{ns_atom}}}published").text[:10]

            authors = [
                a.find(f"{{{ns_atom}}}name").text
                for a in entry.findall(f"{{{ns_atom}}}author")
            ]

            cats = set()
            pc = entry.find(f"{{{ns_arxiv}}}primary_category")
            if pc is not None:
                cats.add(pc.get("term", ""))
            for c in entry.findall(f"{{{ns_arxiv}}}category"):
                cats.add(c.get("term", ""))
            cats.discard("")

            pub_date = datetime.strptime(published, "%Y-%m-%d")

            papers.append({
                "id":         paper_id,
                "title":      title,
                "authors":    authors[:6],
                "abstract":   abstract[:1200],
                "published":  published,
                "categories": list(cats)[:4],
                "url":        f"https://arxiv.org/abs/{paper_id}",
                "pdf_url":    f"https://arxiv.org/pdf/{paper_id}",
                "recent":     pub_date >= cutoff,
            })
        except Exception as e:
            print(f"Entry parse error: {e}")
            continue

    return papers


# ============================================================
# BUILD FAISS INDEX
# ============================================================
def build_papers_index(papers: list):
    global FAISS_INDEX, PAPERS
    PAPERS = papers
    if not papers:
        FAISS_INDEX = None
        return

    texts = [f"{p['title']} {p['abstract']}" for p in papers]
    embs = embedder.encode(
        texts, convert_to_numpy=True, normalize_embeddings=True
    ).astype("float32")

    index = faiss.IndexFlatIP(embs.shape[1])
    index.add(embs)
    FAISS_INDEX = index
    print(f"✅ FAISS index: {len(papers)} papers indexed")


# ============================================================
# SEMANTIC SEARCH
# ============================================================
def search_papers(query: str, top_k: int = 5) -> list:
    if FAISS_INDEX is None or not PAPERS:
        return []
    q_emb = embedder.encode(
        [query], convert_to_numpy=True, normalize_embeddings=True
    ).astype("float32")
    scores, idx = FAISS_INDEX.search(q_emb, min(top_k, len(PAPERS)))
    results = []
    for score, i in zip(scores[0], idx[0]):
        if i >= 0 and float(score) > 0.1:
            results.append({"paper": PAPERS[i], "score": float(score)})
    return results


# ============================================================
# EXPLAIN PAPER IN ARABIC
# ============================================================
def explain_paper_arabic(paper: dict) -> str:
    """Explain a single paper in Arabic using Groq Llama-3.3-70B."""
    prompt = f"""أنت مساعد أكاديمي متخصص. اشرح الورقة البحثية التالية بالعربية الفصحى بشكل واضح ومنظم.

📄 العنوان: {paper['title']}
👥 المؤلفون: {", ".join(paper['authors'][:3])}
📅 تاريخ النشر: {paper['published']}
🏷️ التصنيفات: {", ".join(paper['categories'])}
📝 الملخص الأصلي:
{paper['abstract']}

اكتب شرحاً بالعربية يشمل:

## 🎯 موضوع الورقة
## ❓ المشكلة المطروحة
## 🔧 المنهجية والأساليب
## 📊 أهم النتائج
## 🌟 الأهمية والإسهام العلمي
## 🔗 التطبيقات العملية

اجعل الشرح دقيقاً ومفيداً بلغة عربية سليمة (250-350 كلمة)."""

    try:
        r = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": "أنت خبير أكاديمي يشرح الأبحاث العلمية بالعربية الفصحى بدقة ووضوح."},
                {"role": "user",   "content": prompt}
            ],
            temperature=0.3,
            max_tokens=1200,
        )
        return r.choices[0].message.content.strip()
    except Exception as e:
        return f"⚠️ خطأ في الشرح: {e}"


# ============================================================
# OVERVIEW OF ALL PAPERS
# ============================================================
def summarize_papers_arabic(papers: list, topic: str) -> str:
    papers_text = ""
    for i, p in enumerate(papers[:8], 1):
        papers_text += f"{i}. **{p['title']}** ({p['published']}): {p['abstract'][:300]}...\n\n"

    prompt = f"""أنت باحث أكاديمي. لديك أحدث الأوراق حول "{topic}".

{papers_text}

اكتب تقريراً موجزاً بالعربية يشمل:
1. نظرة عامة على اتجاهات البحث الحالية
2. أبرز الأوراق وما تقدمه
3. الأنماط والمواضيع المشتركة
4. الفجوات البحثية التي تعالجها هذه الأعمال

اجعل التقرير مختصراً ومفيداً (200-350 كلمة)."""

    try:
        r = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.4,
            max_tokens=800,
        )
        return r.choices[0].message.content.strip()
    except Exception as e:
        return f"⚠️ خطأ: {e}"


# ============================================================
# RAG CHAT
# ============================================================
def chat_about_papers(question: str, history: list) -> str:
    if not PAPERS:
        return "⚠️ يرجى جلب الأوراق البحثية أولاً من تبويب **🔍 البحث**."

    relevant = search_papers(question, top_k=4)
    context = ""
    if relevant:
        context = "## الأوراق ذات الصلة:\n\n"
        for r in relevant:
            p = r["paper"]
            context += (
                f"📄 **{p['title']}** ({p['published']})\n"
                f"   {p['abstract'][:400]}...\n"
                f"   🔗 {p['url']}\n\n"
            )

    messages = [{
        "role": "system",
        "content": (
            "أنت مساعد بحثي أكاديمي ذكي. أجب بالعربية حول الأوراق البحثية المجلوبة. "
            "استشهد بالأوراق بالاسم. إذا لم تجد الإجابة، استخدم معرفتك العامة وأشر إلى ذلك."
        )
    }]

    for turn in history[-4:]:
        messages.append({"role": turn["role"], "content": turn["content"]})

    user_content = f"{context}\nسؤال: {question}" if context else question
    messages.append({"role": "user", "content": user_content})

    try:
        r = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            temperature=0.3,
            max_tokens=700,
        )
        return r.choices[0].message.content.strip()
    except Exception as e:
        return f"⚠️ خطأ: {e}"


# ============================================================
# GRADIO HANDLER FUNCTIONS
# ============================================================

def gr_fetch_and_display(query, category_label, max_results, days_back, progress=gr.Progress()):
    category = CATEGORIES.get(category_label, "")
    progress(0.1, desc="🌐 الاتصال بـ arXiv...")
    papers = fetch_arxiv_papers(query, category, int(max_results), int(days_back))

    if not papers:
        return (
            "❌ **لم يتم العثور على أوراق.** جرب كلمات بحث مختلفة.",
            gr.update(choices=[], value=None),
            "❌ لا توجد أوراق"
        )

    progress(0.5, desc="🔢 بناء الفهرس...")
    build_papers_index(papers)
    progress(0.85, desc="📝 تجهيز النتائج...")

    recent_count = sum(1 for p in papers if p["recent"])
    tbl = "| # | العنوان | المؤلف الأول | التاريخ | الحالة |\n|---|---|---|---|---|\n"
    choices = []

    for i, p in enumerate(papers):
        short_title = p["title"][:55] + "…" if len(p["title"]) > 55 else p["title"]
        first_author = p["authors"][0] if p["authors"] else "N/A"
        badge = "🆕 جديدة" if p["recent"] else "📄"
        tbl += f"| {i+1} | {short_title} | {first_author} | {p['published']} | {badge} |\n"
        choices.append(f"{i+1}. {short_title}")

    status_md = (
        f"## ✅ تم جلب **{len(papers)}** ورقة بحثية\n\n"
        f"🆕 جديدة (آخر {days_back} أيام): **{recent_count}** &nbsp;|&nbsp; "
        f"📦 الإجمالي: **{len(papers)}**\n\n---\n\n"
        f"### 📋 قائمة الأوراق\n\n{tbl}"
    )

    progress(1.0)
    return (
        status_md,
        gr.update(choices=choices, value=choices[0] if choices else None),
        f"✅ {len(papers)} ورقة — 🆕 {recent_count} جديدة"
    )


def gr_explain_selected(paper_choice):
    if not paper_choice or not PAPERS:
        return "⚠️ **اجلب الأوراق أولاً** ثم اختر ورقة."
    try:
        idx = int(paper_choice.split(".")[0]) - 1
        paper = PAPERS[idx]
    except Exception:
        return "⚠️ خطأ في قراءة الاختيار."

    header = (
        f"# 📄 {paper['title']}\n\n"
        f"**👥 المؤلفون:** {', '.join(paper['authors'])}\n\n"
        f"**📅 النشر:** {paper['published']} &nbsp;|&nbsp; "
        f"**🏷️ التصنيف:** `{'` · `'.join(paper['categories'])}`\n\n"
        f"🔗 [عرض الورقة]({paper['url']}) &nbsp;|&nbsp; 📥 [تحميل PDF]({paper['pdf_url']})\n\n"
        f"---\n\n## 📝 الملخص الأصلي (بالإنجليزية)\n\n> {paper['abstract']}\n\n"
        f"---\n\n## 🤖 الشرح التفصيلي بالعربية\n*(Llama-3.3-70B via Groq)*\n\n"
    )
    return header + explain_paper_arabic(paper)


def gr_overview(query, progress=gr.Progress()):
    if not PAPERS:
        return "⚠️ اجلب الأوراق أولاً."
    progress(0.3, desc="🤖 توليد النظرة العامة...")
    overview = summarize_papers_arabic(PAPERS, query or "البحث العلمي")
    progress(1.0)
    return f"## 🌐 نظرة عامة على البحث الحالي\n\n{overview}"


def gr_chat_fn(message, history):
    if not message.strip():
        return history, ""
    history_dicts = []
    for pair in history:
        if pair[0]: history_dicts.append({"role": "user",      "content": pair[0]})
        if pair[1]: history_dicts.append({"role": "assistant", "content": pair[1]})
    response = chat_about_papers(message, history_dicts)
    history.append((message, response))
    return history, ""


# ============================================================
# GRADIO INTERFACE
# ============================================================
CSS = """
footer { display: none !important; }
h1 { text-align: center; }
"""

with gr.Blocks(
    theme=gr.themes.Soft(primary_hue="blue", secondary_hue="purple"),
    title="🔬 باحث الأوراق العلمية بالعربية",
    css=CSS,
) as demo:

    gr.Markdown("""
    # 🔬 باحث الأوراق العلمية بالعربية
    **اكتشف أحدث الأبحاث العالمية — مشروحة بالكامل بالعربية**
    *arXiv API · Llama-3.3-70B · FAISS · Gradio 5*
    """)

    fetch_status_bar = gr.Markdown("_لم يتم جلب أي أوراق بعد — ابدأ من تبويب 🔍 البحث_")

    with gr.Tabs():

        # ── Tab 1: SEARCH & FETCH
        with gr.Tab("🔍 البحث والجلب"):
            gr.Markdown("### ⚙️ اضبط معايير البحث ثم اضغط جلب")
            with gr.Row():
                with gr.Column(scale=3):
                    t_query = gr.Textbox(
                        label="🔎 الموضوع / الكلمات المفتاحية",
                        placeholder="مثال: ARIMA forecasting, large language models, inflation...",
                        value="economic forecasting"
                    )
                    t_category = gr.Dropdown(
                        label="📂 التصنيف العلمي",
                        choices=list(CATEGORIES.keys()),
                        value="📊 الاقتصاد / Economics"
                    )
                with gr.Column(scale=1):
                    t_max  = gr.Slider(5,  50, value=15, step=5, label="📊 عدد الأوراق")
                    t_days = gr.Slider(1,  60, value=14, step=1, label="📅 آخر N يوم")
                    btn_fetch = gr.Button("🚀 جلب أحدث الأوراق", variant="primary", size="lg")

            papers_table_md = gr.Markdown("_ستظهر النتائج هنا._")
            paper_selector  = gr.Dropdown(
                label="📄 اختر ورقة للشرح",
                choices=[], interactive=True
            )

        # ── Tab 2: EXPLAIN
        with gr.Tab("📖 شرح الورقة بالعربية"):
            gr.Markdown("### 🤖 شرح تفصيلي كامل بالعربية")
            paper_sel2  = gr.Dropdown(label="📄 اختر الورقة", choices=[], interactive=True)
            btn_explain = gr.Button("📖 اشرح بالعربية", variant="primary", size="lg")
            explanation_out = gr.Markdown("_اجلب الأوراق ثم اختر ورقة._")

        # ── Tab 3: OVERVIEW
        with gr.Tab("🌐 نظرة عامة"):
            gr.Markdown("### 📊 تقرير شامل بالعربية عن جميع الأوراق")
            btn_overview = gr.Button("🤖 توليد التقرير الشامل", variant="primary")
            overview_out = gr.Markdown("_اجلب الأوراق أولاً._")

        # ── Tab 4: CHAT
        with gr.Tab("💬 محادثة الأبحاث"):
            gr.Markdown("### 🤖 اسأل عن الأوراق بالعربية أو الإنجليزية")
            chatbot_ui = gr.Chatbot(
                label="مساعد الأبحاث",
                height=460, rtl=True, bubble_full_width=False
            )
            with gr.Row():
                chat_in  = gr.Textbox(
                    label="سؤالك",
                    placeholder="مثال: ما هي أحدث أساليب التنبؤ الاقتصادي؟",
                    scale=5
                )
                btn_send = gr.Button("إرسال ✉️", variant="primary", scale=1)
            btn_clear = gr.Button("🗑️ مسح", size="sm")

            gr.Markdown("""
            **💡 أمثلة:**
            - ما هي أحدث الأساليب في التنبؤ بالتضخم؟
            - لخص أهم نتائج الأوراق المجلوبة
            - أي ورقة تتحدث عن نماذج ARIMA؟
            - قارن بين الأوراق من حيث المنهجية
            """)

        # ── Tab 5: ABOUT
        with gr.Tab("ℹ️ حول التطبيق"):
            gr.Markdown("""
            ## 🔬 باحث الأوراق العلمية بالعربية

            ### ⚙️ المعمارية
            ```
            [arXiv API] → [FAISS + MiniLM] → [Groq Llama-3.3-70B] → [شرح عربي]
            ```

            | المكوّن | التقنية |
            |---------|---------|
            | 🌐 جلب الأوراق | arXiv REST API (مجاني) |
            | 🔢 الفهرسة | FAISS IndexFlatIP |
            | 🧬 التضمين | multilingual-MiniLM-L12-v2 |
            | 🤖 الشرح | Llama-3.3-70B عبر Groq |
            | 🖥️ الواجهة | Gradio 5 |

            ### 🚀 الإعداد
            1. أضف `GROQ_API_KEY` في Secrets
            2. انتظر تحميل النماذج (~1 دقيقة)
            3. اختر موضوعاً واضغط **جلب أحدث الأوراق**
            """)

    # ── EVENT WIRING
    btn_fetch.click(
        gr_fetch_and_display,
        inputs=[t_query, t_category, t_max, t_days],
        outputs=[papers_table_md, paper_selector, fetch_status_bar]
    )
    paper_selector.change(
        lambda x: gr.update(value=x),
        inputs=[paper_selector], outputs=[paper_sel2]
    )
    btn_explain.click(gr_explain_selected,  inputs=[paper_sel2],          outputs=[explanation_out])
    btn_overview.click(gr_overview,         inputs=[t_query],             outputs=[overview_out])
    btn_send.click(gr_chat_fn,              inputs=[chat_in, chatbot_ui], outputs=[chatbot_ui, chat_in])
    chat_in.submit(gr_chat_fn,              inputs=[chat_in, chatbot_ui], outputs=[chatbot_ui, chat_in])
    btn_clear.click(lambda: ([], ""),       outputs=[chatbot_ui, chat_in])


if __name__ == "__main__":
    demo.launch()
