<p align="center">
  <img src="docs/banner.webp" alt="Sanad: company policies answered in Arabic, with the article and page behind every answer" width="100%">
</p>

<h1 align="center">Sanad · سند</h1>

<p align="center">
  <b>Company policies, answered with the source.</b><br>Employees ask in formal or Egyptian Arabic, and Sanad answers from the company’s own documents,<br>naming the article and page behind every answer.
</p>

<p align="center">
  <a href="https://github.com/abdallah-XD/sanad/actions/workflows/ci.yml"><img src="https://github.com/abdallah-XD/sanad/actions/workflows/ci.yml/badge.svg" alt="Tests"></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/ChromaDB-FF6F3C" alt="ChromaDB">
  <img src="https://img.shields.io/badge/React-TypeScript-3178C6?logo=react&logoColor=white" alt="React and TypeScript">
</p>

<p align="center">
  <a href="#what-it-does">What it does</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#results">Results</a> ·
  <a href="#run-it">Run it</a> ·
  <a href="#privacy">Privacy</a>
</p>

<p align="center" dir="rtl">
  سند يجيب عن أسئلة الموظفين من لوائح الشركة ومستنداتها، بالفصحى أو العامية، ومع كل إجابة رقم المادة والصفحة.
</p>

![The start screen, with a sample policy loaded and suggested questions](docs/start-screen.png)

## What it does

- **Reads the documents a company already has.** PDF and Word files are split by article (المادة), keeping each one's number, title, chapter and page.
- **Searches in three ways and merges the results:**
  - by article number, when the question names one (المادة 21، مادة ٢١),
  - by meaning, comparing the question and the text as multilingual vectors,
  - by matching words, with BM25 tuned for Arabic: one spelling per letter, question words ignored, and forms of a word brought together (المورد، الموردين، وموردون).
- **Answers only from what it found.** An answer that contains a number missing from the source text is rejected, and when the documents have no answer it says so.
- **Listens and speaks.** Questions can be spoken (Whisper, on the computer) and answers read aloud.
- **Runs hosted or fully local.** The language model can be an API or a local model through Ollama.

## How it works

```mermaid
flowchart TB
  Q[Question<br>typed or spoken] -->|names an article| N[That article]
  Q --> V[Search by meaning<br>vectors]
  Q --> K[Search by words<br>BM25 for Arabic]
  V --> M[Merged ranking<br>RRF]
  K --> M
  N --> L[Language model<br>hosted or local]
  M --> L
  L --> C{Numbers in the source?}
  C -->|yes| A[Answer, article, page]
  C -->|no| X[Rejected]
```

| Part | Built with |
|---|---|
| Documents to articles | PyMuPDF, python-docx, EasyOCR for scans |
| Search by meaning | sentence-transformers, ChromaDB |
| Search by words | BM25 with an Arabic tokenizer |
| Merging | Reciprocal rank fusion |
| Server | FastAPI |
| Interface | React and TypeScript, right to left |

## Results

Search by article number and by words, with no model of any kind, on 18 questions that were written before the search was tuned and only measured:

| Questions | Right article first | In the first three |
|---|---:|---:|
| Naming an article (2) | 2 | 2 |
| Formal Arabic (9) | 9 | 9 |
| Egyptian Arabic (7) | 2 | 4 |
| **All (18)** | **13** | **15** |

Egyptian questions often share no words with a policy, which is what the search by meaning is for. Its own score is not here yet: `evaluation/evaluate_retrieval.py` prints it on a machine with the embedding model.

## Run it

You need Python 3.11 or newer and Node 20 or newer.

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate            # Linux and macOS: source .venv/bin/activate
pip install -r requirements.txt
copy ..\.env.example .env         # Linux and macOS: cp ../.env.example .env
uvicorn app.main:app --port 8000
```

Before the last command, set two things in `backend/.env`:

- **The language model:** put your key in `API_KEY`, or set `LLM_PROVIDER=ollama` to use a local one.
- **Who may use it:** choose a password in `APP_ACCESS_TOKEN` and the page will ask for it. If only
  you can reach the app, set `ALLOW_UNAUTHENTICATED_LOCAL=true` instead. With neither, every request is refused.

The first start downloads the multilingual embedding model once (about 470 MB) and indexes the sample policy. Then, in a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173.

For a small server, `backend/requirements-slim.txt` leaves out the embedding model, OCR and Whisper. Sanad then searches by article number and by words only, which is weaker on Egyptian questions that share no words with the text.

## Tests and evaluation

```bash
cd backend
python -m pytest ../tests
cd ..
python evaluation/evaluate_retrieval.py
```

The evaluation asks 50 questions about the sample policy and reports how often the right article comes first, for each kind of search. It needs no API key.

## The sample

`samples/sample_regulation.docx` is an invented purchasing policy for a company that does not exist, written for this project by [`samples/make_sample.py`](samples/make_sample.py). Replace it with your own documents from the interface.

## Privacy

With a hosted model, the question and the articles found leave your computer. Reading answers aloud uses Microsoft's online voices; set `ENABLE_VOICE_OUTPUT=false` to turn it off. With Ollama and voice output off, everything stays local.

## Author

[Abdallah El-Mallah](https://github.com/abdallah-XD)
