---
title: Arabic Scientific Paper Discovery Chatbot
emoji: 🔬
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 5.23.0
app_file: app.py
pinned: false
license: mit
---

# 🔬 باحث الأوراق العلمية بالعربية

## ✨ الميزات
- 🔍 جلب أحدث الأوراق من arXiv (مجاناً)
- 📖 شرح تفصيلي بالعربية لكل ورقة
- 🌐 تقرير شامل عن اتجاهات البحث
- 💬 محادثة ذكية RAG بالعربية
- ⚡ بحث دلالي بـ FAISS

## 🚀 الإعداد
1. أضف `GROQ_API_KEY` في Secrets
2. انتظر تحميل النماذج
3. ابحث واجلب وتعلّم!

## 🛠️ Stack
| Component  | Technology             |
|------------|------------------------|
| LLM        | Llama-3.3-70B via Groq |
| Embeddings | multilingual-MiniLM-L12|
| Search     | FAISS                  |
| Papers     | arXiv API (free)       |
| Interface  | Gradio 5               |
