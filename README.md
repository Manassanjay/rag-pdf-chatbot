# RAG PDF Chatbot

Chat with Blue Bird's 2024 annual report (`annreport.pdf`). Built with LangChain, Chroma, `sentence-transformers/all-MiniLM-L6-v2` embeddings and `Qwen/Qwen2.5-1.5B-Instruct`, running fully locally on an 8 GB MacBook Air.

It answers from the report only, shows the pages each answer was based on, and says "I don't know" when the report doesn't contain the answer. The repo also includes a 20-question golden set so every change can be scored instead of guessed.

<!-- Add a screenshot or GIF of the bot answering a question here, e.g. docs/demo.png -->

## How it works

```text
PDF (annreport.pdf)
  → split (RecursiveCharacterTextSplitter, 1000 chars, 100 overlap)
  → embeddings (all-MiniLM-L6-v2)
  → Chroma (saved in chroma_db, top-10 similarity retrieval)
  → prompt (answer only from context, no calculations, abstain if missing)
  → Qwen2.5-1.5B-Instruct (local, deterministic: do_sample=False)
  → answer + source page numbers
```

The vector database is built on the first run and loaded from disk on later runs.

## Project structure

| File | What it does |
|---|---|
| `ingest.py` | Embeddings, build-or-load the Chroma DB, and `get_retriever()` |
| `chain.py` | `format_docs`, the local LLM pipeline, the prompt template and `rag_chain` |
| `app.py` | Interactive chat loop. Source pages are hidden when the model refuses to answer (`REFUSAL_PHRASES`) |
| `eval.py` | The 20-question golden set and the evaluation loop |

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install langchain langchain-community langchain-text-splitters langchain-chroma \
  langchain-huggingface langchain-core python-dotenv pypdf transformers \
  sentence-transformers accelerate
python3 app.py
```

- The first run downloads the model (a few GB) and builds `chroma_db`, so it takes a while. Later runs start much faster.
- A Hugging Face token is optional. If you have one, put `HF_TOKEN=...` in a `.env` file for faster downloads. Never commit `.env`.
- If you change the PDF, the chunk settings or the embedding model, delete `chroma_db` so it is rebuilt.

To run the golden set:

```bash
python3 eval.py
```

## Results

20 hand-written questions about one report (16 answerable, 4 not answerable from the report). Graded manually; I confirmed the 6 failures by hand.

| Metric | Score |
|---|---|
| Overall | 14/20 (70%) |
| Answerable questions | 11/16 (68.8%) |
| Correct "I don't know" | 3/4 (75%) |

Setup for this run: `Qwen/Qwen2.5-1.5B-Instruct` locally, top-10 similarity retrieval, chunk size 1000 / overlap 100, `all-MiniLM-L6-v2` embeddings.

All 6 misses are **generation failures** (not retrieval)—top-10 similarity retrieval already surfaced the relevant sections/pages, and the `Qwen2.5-1.5B-Instruct` reader broke down due to table/column alignment errors, wrong-period or adjacent-line selection, false abstentions, and entity-override hallucinations under dense numeric context.

| # | Question | Expected | Bot Answer | Where it broke | Why (generation root cause) |
|---|---|---|---|---|---|
| 4 | R&D spend (FY24) | `$9.4M` | `I don't know.` | Generation (false abstention) | Financial pages were retrieved (`[0, 5, 6, 7, 8, 21, 52, 66]`), but **generation** failed due to a false abstention / missed line-item extraction on the 1.5B model. |
| 5 | Adjusted EBITDA & margin (FY24) | `$182,909 thousand, 13.6%` | `$87,927M, 7.8%` | Generation (wrong year/unit) | Right financial/MD&A pages were retrieved (`[5, 7, 8, 52, 54, 62, 65, 66, 70]`), but **generation** failed due to period/column mismatch (FY23 vs. FY24) and unit/scale corruption. |
| 12 | Revolving credit availability | `$143.3M` | `$25.0M` | Generation (wrong line item) | Debt/liquidity footnote pages were retrieved (`[54, 55, 57, 82, 84, 85, 86, 87]`), but **generation** failed by picking an adjacent figure from dense footnote text/tables. |
| 15 | Net income (FY23) | `$23,812 thousand` | `I don't know.` | Generation (false abstention) | Income statement pages were retrieved (`[5, 7, 8, 52, 65, 66, 67, 70, 100]`), yet **generation** failed with an over-cautious refusal. |
| 17 | % increase in buses sold (FY24) | `6%` | `14.6%` | Generation (wrong metric) | MD&A summary pages were retrieved (`[49, 52, 53, 56, 71, 93]`), but **generation** failed by latching onto a different percentage/metric in the context. |
| 19 | IC Bus net sales (2024) | `I don't know.` | `$1,242,885 thousand` | Generation (entity override) | Competitor mentions (`[19, 20, 44]`) and Blue Bird revenue pages (`[49, 52, 71, 93]`) were retrieved, and **generation** failed via entity-override hallucination—mapping Blue Bird's figure onto IC Bus despite prompt rules and negative examples. |

*Note: Page numbers in brackets are raw 0-indexed PyPDF metadata.* With only 20 questions, each one is worth 5 points, so treat this as a signal, not a benchmark.

### The most interesting failure: entity override

The report names IC Bus and Thomas Built Buses (competitors, pages 25 and 30) but gives no sales data for them. Asked for IC Bus's net sales, the model answered with `$1,242,885 thousand`, which is Blue Bird's own 2024 Bus segment net sales (page 50). The prompt explicitly banned attributing figures to other companies and included a `Thomas Built Buses` refusal example, but the 1.5B model still mapped the figure onto the wrong entity instead of abstaining.

## What broke

- Retrieval missed facts → tested MMR, then reverted to top-10 similarity retrieval after MMR underperformed on this report
- Tried swapping embeddings from `sentence-transformers/all-MiniLM-L6-v2` to `BAAI/bge-small-en-v1.5`, then reverted to `all-MiniLM-L6-v2` after it didn't work properly
- `format_docs` wasn't wired into the chain → fixed (the prompt had been receiving raw `Document` objects)
- Random sampling gave inconsistent answers → set `do_sample=False`
- Refusal checks missed phrased "I don't know" replies → added `REFUSAL_PHRASES` gating before printing source pages
- Model added unrelated numbers or pulled wrong periods/lines (FY24 EBITDA, revolving credit availability, % bus sales growth) — a stricter prompt helped but did not fully fix it
- Entity-override hallucination despite prompt rules and negative few-shot examples: the prompt explicitly banned cross-company attribution and included a `Thomas Built Buses` refusal example, but the 1.5B model still mapped Blue Bird's `$1,242,885 thousand` figure onto IC Bus (an entity named in the report with no sales data)
- Hardware limits → hosted Hugging Face inference needed paid credits, and a 3B model ran out of memory on 8 GB, so I run a 1.5B model locally

## Limitations and next steps

- A sub-2B local model, one report, and 20 questions.
- Table values look like a weak spot: 3 of the 6 misses involved a wrong value, year or metric.
- Prompt and few-shot rules did not reliably block entity-override hallucinations when the context was full of numbers.

Next:

- Hybrid search (BM25 + embeddings)
- A pre-generation entity/grounding check
- A larger reader model, to compare against the 1.5B baseline
- A chat UI