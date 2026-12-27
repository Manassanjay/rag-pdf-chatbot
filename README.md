# RAG PDF Chatbot

Chat with Blue Bird's 2024 annual report (`annreport.pdf`). Built with LangChain, Chroma, `BAAI/bge-small-en-v1.5` embeddings and `Qwen/Qwen2.5-1.5B-Instruct`, running fully locally on an 8 GB MacBook Air.

It answers from the report only, shows the pages each answer was based on, and says "I don't know" when the report doesn't contain the answer. The repo also includes a 20-question golden set so every change can be scored instead of guessed.

<!-- Add a screenshot or GIF of the bot answering a question here, e.g. docs/demo.png -->

## How it works

PDF (`annreport.pdf`) → split (`RecursiveCharacterTextSplitter`, 1000 chars, 100 overlap) → embeddings (`BAAI/bge-small-en-v1.5`) → Chroma (saved in `chroma_db`, top-10 similarity retrieval) → prompt (answer only from context, no calculations, abstain if missing) → `Qwen2.5-1.5B-Instruct` (local, deterministic: `do_sample=False`) → answer + source page numbers.

The vector database is built on the first run and loaded from disk on later runs.

## Project structure

| File | What it does |
|---|---|
| `ingest.py` | Embeddings, build-or-load the Chroma DB, and `get_retriever()` |
| `chain.py` | `format_docs`, the local LLM pipeline, the prompt template and `rag_chain` |
| `app.py` | Interactive chat loop. Source pages are hidden when the model refuses to answer (`REFUSAL_PHRASES`) |
| `eval.py` | The 20-question golden set and the evaluation loop |

## Setup

    python3 -m venv venv
    source venv/bin/activate
    pip install langchain langchain-community langchain-text-splitters langchain-chroma langchain-huggingface langchain-core python-dotenv pypdf transformers sentence-transformers accelerate
    python3 app.py

- The first run downloads the model (a few GB) and builds `chroma_db`, so it takes a while. Later runs start much faster.
- A Hugging Face token is optional. If you have one, put `HF_TOKEN=...` in a `.env` file for faster downloads. Never commit `.env`.
- If you change the PDF, the chunk settings or the embedding model, delete `chroma_db` so it is rebuilt.

To run the golden set:

    python3 eval.py

## Results

20 hand-written questions about one report (16 answerable, 4 not answerable from the report). Graded manually; I confirmed the 6 failures by hand and inspected retrieved chunks for all 6 misses.

| Metric | Score |
|---|---|
| Overall | 14/20 (70%) |
| Answerable questions | 11/16 (68.8%) |
| Correct "I don't know" | 3/4 (75%) |

Setup for this run: `Qwen/Qwen2.5-1.5B-Instruct` locally, top-10 similarity retrieval, chunk size 1000 / overlap 100, `BAAI/bge-small-en-v1.5` embeddings.

Most misses are **generation/context-selection failures**, with **1 borderline retrieval/coverage gap** (R&D spend): top-10 similarity retrieval already surfaced the relevant sections/pages for #5, #12, #15, #17, and #19, while `Qwen2.5-1.5B-Instruct` broke down due to table/column alignment errors, wrong-period or adjacent-line selection, false abstentions, and entity-override hallucinations under dense numeric context.

| # | Question | Expected | Bot Answer | Where it broke | Why (root cause) |
|---|---|---|---|---|---|
| 4 | R&D spend (FY24) | `$9.4M` | `I don't know.` | Retrieval / chunking (borderline) + abstention | Top-10 pulled p.67 (income statement top lines), p.53 (FY23/FY22), and CEO letter/DOE grant text without surfacing a clear R&D line-item/footnote chunk. |
| 5 | Adjusted EBITDA & margin (FY24) | `$182,909 thousand, 13.6%` | `$87,927M, 7.8%` | Generation (wrong year/unit) | p.9 (FY24 EBITDA mention) and p.55 (reconciliation table) were retrieved, but the 1.5B reader pulled FY23-era figures and corrupted units/margin. |
| 12 | Revolving credit availability | `$143.3M` | `$25.0M` | Generation / chunking dilution | Debt/liquidity footnote pages (`p.83–88`) were retrieved (including the `$25.0M` letter-of-credit sub-facility on p.88), and the reader latched onto a sub-limit instead of available borrowing. |
| 15 | Net income (FY23) | `$23,812 thousand` | `I don't know.` | Generation (false abstention) | p.68 literally contains `Net income (loss) $ 105,547 $ 23,812 $ (45,759)` alongside p.67; refusing here is a pure reader failure. |
| 17 | % increase in buses sold (FY24) | `6%` | `14.6%` | Generation (wrong metric) | p.50 (`5.7%` units booked) and p.53 (`43.0%` FY23 vs FY22, `14.6%` avg sales price) were retrieved, and the reader grabbed `14.6%` from pricing/prior-year narrative. |
| 19 | IC Bus net sales (2024) | `I don't know.` | `$1,242,885 thousand` | Generation + retrieval noise | Competitor pages (`p.20–21`, `p.45`) and Blue Bird revenue tables (`p.50`, `p.53`, `p.94`) were retrieved together, and the reader mapped Blue Bird's Bus segment figure onto IC Bus. |

*Note: Page numbers in brackets are raw 0-indexed PyPDF metadata in the eval table, and 1-indexed in the chunk inspection notes.* With only 20 questions, each one is worth 5 points, so treat this as a signal, not a benchmark.

### The most interesting failure: entity override

The report names IC Bus and Thomas Built Buses (competitors) but gives no sales data for them. Asked for IC Bus's net sales, the model answered with `$1,242,885 thousand`, which is Blue Bird's own 2024 Bus segment net sales (page 50). The prompt explicitly banned attributing figures to other companies and included a `Thomas Built Buses` refusal example, but the 1.5B model still mapped the figure onto the wrong entity instead of abstaining.

## What broke

- Retrieval missed facts → tested MMR, then reverted to top-10 similarity retrieval after MMR underperformed on this report
- Embeddings → swapped from `sentence-transformers/all-MiniLM-L6-v2` to `BAAI/bge-small-en-v1.5`, which worked better on this report and stayed as the final embedding model
- Duplicate/near-duplicate chunks in top-10 → pages like `p.88` (Q12) and `p.50`/`p.53`/`p.72`/`p.94` (Q17/Q19) repeated in `k=10`, crowding out niche footnotes like R&D
- Flattened PDF tables → `pypdf` space-separated columns make it easy for a 1.5B reader to mix FY22/FY23/FY24 figures or sub-limits
- `format_docs` wasn't wired into the chain → fixed (the prompt had been receiving raw `Document` objects)
- Random sampling gave inconsistent answers → set `do_sample=False`
- Refusal checks missed phrased "I don't know" replies → added `REFUSAL_PHRASES` gating before printing source pages (note: hiding `Sources:` on refusals also hides retrieved pages from eval logs unless logged separately)
- Model added unrelated numbers or pulled wrong periods/lines (FY24 EBITDA, revolving credit availability, % bus sales growth) — a stricter prompt helped but did not fully fix it
- Entity-override hallucination despite prompt rules and negative few-shot examples: the prompt explicitly banned cross-company attribution and included a `Thomas Built Buses` refusal example, but the 1.5B model still mapped Blue Bird's `$1,242,885 thousand` figure onto IC Bus (an entity named in the report with no sales data)
- Hardware limits → hosted Hugging Face inference needed paid credits, and a 3B model ran out of memory on 8 GB, so I run a 1.5B model locally

## Limitations and next steps

- A sub-2B local model, one report, and 20 questions.
- Table values and dense footnotes remain the main weak spot (5/6 misses are generation/context-selection failures; 1/6 is a borderline retrieval/coverage gap on R&D).
- Prompt and few-shot rules did not reliably block entity-override hallucinations when the context was full of numbers.

Next:

- Hybrid search (BM25 + embeddings) plus deduplicating/reranking top-10 chunks
- Log retrieved `source_docs` separately from gated `Sources:` output in `eval.py`
- A pre-generation entity/grounding check
- A larger reader model, to compare against the 1.5B baseline
- A chat UI