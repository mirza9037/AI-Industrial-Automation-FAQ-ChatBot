# Industrial Automation FAQ Chatbot

A retrieval-based FAQ chatbot for the **Industrial Automation** domain, built as part of the CE-AI-Ind (Artificial Intelligence in Industrial Automation) course project at UIT University.

## 📌 Overview

This chatbot accepts natural-language queries from engineers, technicians, and students and retrieves the most semantically similar answer from a curated FAQ dataset using **sentence embeddings** and **cosine similarity**.

- **Domain:** Industrial Automation (PLC, Edge Computing, Modbus, AI, Networking)
- **Model:** `all-MiniLM-L6-v2` (SentenceTransformers)
- **Language:** Python 3.12

## 👥 Authors

| Name | Roll No |
|---|---|
| Mirza Obaidullah Baig | 22FA-020-CE |
| Syed Naqi Abbas Zaidi | 22FA-008-CE |

## 🚀 Features

- ✅ 50 curated FAQ pairs across 5 industrial sub-domains
- ✅ Full NLP preprocessing pipeline (lowercasing → punctuation removal → stopword removal)
- ✅ Dense sentence embeddings (384-dimensional vectors)
- ✅ Cosine similarity-based retrieval
- ✅ Confidence threshold mechanism (fallback for out-of-domain queries)
- ✅ Evaluated on 17 test queries — 14 answered, 3 correctly rejected

## 📂 Project Structure

```
├── chatbot_project.py      # Main chatbot implementation
├── faq_dataset.csv         # FAQ dataset (50 Q&A pairs)
├── Report.pdf              # Project report
├── Project for CE-AI-Ind.pdf  # Assignment specification
├── Launch Chatbot.bat      # Windows launcher script
└── requirements (install via pip)
```

## 🛠️ Installation

```bash
# Create a virtual environment (optional but recommended)
python -m venv .venv
.venv\Scripts\activate

# Install dependencies
pip install sentence-transformers scikit-learn numpy pandas nltk
```

## ▶️ Usage

```bash
python chatbot_project.py
```

Or simply double-click **Launch Chatbot.bat** on Windows.

## 📊 Evaluation Results

| Category | Queries | Correct |
|---|---|---|
| Direct / Near-Exact Matches | 7 | 7 |
| Paraphrased / Noisy / Spelling Errors | 7 | 7 |
| Out-of-Domain (Fallback) | 3 | 3 |
| **Total** | **17** | **17 (100%)** |

Average similarity score (answered queries): **0.8472**

## 🤖 Methodology

1. **Text Preprocessing** — lowercase, punctuation removal, stopword removal (NLTK)
2. **Text Representation** — `all-MiniLM-L6-v2` sentence embeddings (384-dim)
3. **Similarity Computation** — cosine similarity against all 50 FAQ embeddings
4. **Confidence Handling** — threshold = 0.5; fallback response if score < 0.5

## 📚 References

- Reimers & Gurevych, "Sentence-BERT," EMNLP 2019
- HuggingFace, all-MiniLM-L6-v2 model card
- Pedregosa et al., "Scikit-learn," JMLR 2011

## ⚠️ Academic Integrity

AI-assisted tools were used solely as a coding and debugging aid, in accordance with §7 of the project specification. All code, analysis, and written content have been fully understood and authored by the students.
