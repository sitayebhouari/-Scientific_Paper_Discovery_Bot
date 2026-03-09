# 🔬 Scientific Paper Discovery Bot v7.4

An AI-powered academic research assistant that makes scientific literature accessible to everyone.

## 🔗 Live Demo
👉 [Try it on Hugging Face Spaces](https://huggingface.co/spaces/sitayeb/Scientific_Paper_Discovery_Bot)

## ✨ Features
- 📡 Dual-source fetching: arXiv + CrossRef
- 🌐 Precision Global Search (relevance-sorted)
- 🧠 AI Explanations via Llama 3.3 70B (Arabic & English)
- 💬 Semantic Chat with FAISS vector search
- 📄 One-click PDF export
- 📊 Citation analytics dashboard
- ⭐ Save favorite papers
- 🔔 Auto-fetch monitoring

## 🛠️ Tech Stack
| Component | Technology |
|---|---|
| Language Model | Llama 3.3 70B (Groq API) |
| Semantic Search | FAISS + MiniLM-L12-v2 |
| Sources | arXiv API + CrossRef API |
| Citations | Semantic Scholar |
| UI | Gradio |
| PDF Export | ReportLab |

## 🚀 Run Locally
\```bash
git clone https://github.com/YOUR_USERNAME/Scientific_Paper_Discovery_Bot.git
cd Scientific_Paper_Discovery_Bot
pip install -r requirements.txt
python app.py
\```

## 🔑 Environment Variables
\```
GROQ_API_KEY=your_groq_api_key
S2_API_KEY=your_semantic_scholar_key (optional)
\```
