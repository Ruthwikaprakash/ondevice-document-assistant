# On-device document Q&A with page citations

Runs fully on your laptop. No paid API, no cloud model. Tested setup: fill in your OS, RAM and CPU here.

## Run it (needs Python 3.9+ and internet once, for setup)
1. Install Ollama from https://ollama.com
2. `ollama pull qwen2.5:1.5b`
3. `pip install -r requirements.txt`
4. Save your document (40+ pages, text PDF) as `data/document.pdf`
5. `python rag.py`

## Evaluate
    python evaluate.py --out results_before.csv
    python evaluate.py --chunk-words 120 --out results_after.csv
Mark `correct` and `made_up` in each file, then `python score.py results_before.csv`.

## How it works
PDF text is split per page into overlapping word chunks. BM25 picks the 4 best chunks.
The model answers only from them, or replies NOT IN DOCUMENT. The source pages are shown.

## Limits
Keyword search misses synonyms. Scanned pages and complex tables are read poorly.
