"""On-device question answering over one PDF, with page citations.
Retrieval: BM25 (written here, no library). Generation: a small model in Ollama."""
import argparse, json, math, re, sys, urllib.request
from collections import Counter
from pypdf import PdfReader

OLLAMA = "http://localhost:11434"
NOT_FOUND = "NOT IN DOCUMENT"
STOP = set("a an the is are was were be of in on to for and or what which who how many does do this that with as by at from".split())

def tokens(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]

def load_chunks(pdf, size=220, overlap=40):
    """Split each page into word windows. A chunk never crosses pages, so its citation is exact."""
    chunks = []
    for page_no, page in enumerate(PdfReader(pdf).pages, 1):
        words = (page.extract_text() or "").split()
        for start in range(0, len(words), size - overlap):
            chunks.append({"page": page_no, "text": " ".join(words[start:start + size])})
            if start + size >= len(words):
                break
    if not chunks:
        sys.exit("No text found. The PDF is probably scanned; use a text PDF.")
    return chunks

class BM25:
    def __init__(self, chunks, k1=1.5, b=0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.tf = [Counter(tokens(c["text"])) for c in chunks]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / len(self.len) or 1
        df = Counter(w for t in self.tf for w in t)
        n = len(chunks)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    def search(self, query, top=4):
        scores = []
        for i, tf in enumerate(self.tf):
            norm = self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
            s = sum(self.idf[w] * tf[w] * (self.k1 + 1) / (tf[w] + norm) for w in tokens(query) if w in tf)
            if s > 0:
                scores.append((s, i))
        return [self.chunks[i] for _, i in sorted(scores, reverse=True)[:top]]

def generate(model, prompt):
    body = json.dumps({"model": model, "prompt": prompt, "stream": False,
                       "options": {"temperature": 0, "num_ctx": 4096}}).encode()
    req = urllib.request.Request(OLLAMA + "/api/generate", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)["response"].strip()

def answer(index, model, question, top=4):
    hits = index.search(question, top)
    if not hits:
        return NOT_FOUND, []
    context = "\n\n".join(f"[page {c['page']}] {c['text']}" for c in hits)
    prompt = (f"Answer the question using ONLY the passages below. Cite the page like (page 12). "
              f"If the passages do not contain the answer, reply exactly: {NOT_FOUND}\n\n"
              f"{context}\n\nQuestion: {question}\nAnswer:")
    return generate(model, prompt), hits

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default="data/document.pdf")
    ap.add_argument("--model", default="qwen2.5:1.5b")
    ap.add_argument("--chunk-words", type=int, default=220)
    a = ap.parse_args()
    index = BM25(load_chunks(a.pdf, a.chunk_words))
    while True:
        q = input("\nQuestion (blank to quit): ").strip()
        if not q:
            break
        text, hits = answer(index, a.model, q)
        print("\n" + text)
        for c in hits:
            print(f"\n  Source, page {c['page']}: {c['text'][:250]}...")
