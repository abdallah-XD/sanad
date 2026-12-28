# Arabic Document Assistant

Ask an Arabic regulation or policy a question, in formal Arabic or Egyptian, and get an answer built only from its text, with the article number and page it came from.

مساعد يجيب عن أسئلتك من نص اللائحة أو المستند العربي نفسه، بالفصحى أو العامية، ويذكر رقم المادة والصفحة.

## What it does

- Reads PDF and Word files and splits them by article (المادة), keeping each article's number, title, chapter and page.
- Finds an article directly when the question names its number, in Arabic or Western digits.
- Otherwise searches the text with Arabic keyword search (BM25). When an embedding model is installed it also searches by meaning, and merges both rankings.
- Sends only the articles it found to the language model, then rejects an answer whose numbers do not appear in them.
- Says that the document has no answer when it finds nothing suitable.
- Accepts spoken questions (Whisper, on the computer) and can read answers aloud.

The language model can be a hosted one or a local one through Ollama.

## How well it finds the right article

Measured on the sample regulation in [`samples/`](samples), 27 articles, with keyword search only and no language model. The question sets are in [`evaluation/`](evaluation).

| Questions | Right article first | In the first three |
|---|---|---|
| Tuning set, 32 questions, used while improving the search | 78.1% | 90.6% |
| Final set, 18 questions, written before the keyword search was changed and only measured | 72.2% | 83.3% |
| – formal Arabic (9) | 100% | 100% |
| – Egyptian (7) | 28.6% | 57.1% |
| – by article number (2) | 100% | 100% |

Before the changes, the tuning set stood at 59.4% first and 75.0% in the first three. Most of the gain came from three things: reading chapters from the document instead of assuming them, ignoring question words, and matching the forms of a word (المورد، الموردين، وموردون).

Limits worth knowing:

- The sets are small and written by one person for one document, so treat the figures as a check on changes, not as a promise for other documents.
- Egyptian questions that share no words with the article ("ناخده؟" for "يُقبل") are where keyword search fails. Search by meaning is meant to cover this, but it has not been measured yet.
- Answer quality depends on the language model and is not measured here.

Run it again, without any API key:

```bash
python evaluation/evaluate_retrieval.py
```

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

Put your key in `backend/.env` as `API_KEY`, or set `LLM_PROVIDER=ollama` to use a local model. The sample regulation is indexed on the first start. Then, in a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173.

`backend/requirements-slim.txt` leaves out the embedding model, OCR and Whisper, for a small server. The app then uses keyword search only.

## Tests

```bash
cd backend
python -m pytest ../tests
```

## How it is put together

```
question ─┬─ names an article ──────────────► that article
          └─ keyword search ─┐
             search by meaning ┴─ merged ranking ─► articles ─► language model ─► checks ─► answer with sources
```

- `backend/app/services/parsing`, `chunking`: file to text to articles
- `backend/app/services/retrieval`: BM25, vectors (ChromaDB) and the merge (reciprocal rank fusion)
- `backend/app/services/generation`: prompt, model calls and the checks on the answer
- `frontend`: React and TypeScript, right to left

## About the sample

`samples/sample_regulation.docx` is an invented purchasing regulation for a company that does not exist, written for this project by [`samples/make_sample.py`](samples/make_sample.py).

## Privacy

With a hosted model, the question and the articles found leave your computer. Reading answers aloud uses Microsoft's online voices; set `ENABLE_VOICE_OUTPUT=false` to turn it off. With Ollama and voice output off, everything stays local.
