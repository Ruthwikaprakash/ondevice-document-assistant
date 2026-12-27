"""Run all test questions and save answers, pages and timing. You then mark them by hand."""
import argparse, csv, json, time, urllib.request
import rag

ap = argparse.ArgumentParser()
ap.add_argument("--pdf", default="data/document.pdf")
ap.add_argument("--model", default="qwen2.5:1.5b")
ap.add_argument("--chunk-words", type=int, default=220)
ap.add_argument("--out", default="results_before.csv")
a = ap.parse_args()

rows = [r for r in csv.DictReader(open("questions.csv", encoding="utf-8-sig")) if r["question"].strip()]
if not rows:
    raise SystemExit("questions.csv has no questions yet.")
index = rag.BM25(rag.load_chunks(a.pdf, a.chunk_words))
rag.generate(a.model, "hi")  # warm up so model loading is not counted
times = []
with open(a.out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["id", "type", "question", "expected", "answer", "pages_used", "seconds", "correct(1/0)", "made_up(1/0)"])
    for r in rows:
        start = time.perf_counter()
        text, hits = rag.answer(index, a.model, r["question"])
        times.append(time.perf_counter() - start)
        w.writerow([r["id"], r["type"], r["question"], r["expected"], text,
                    " ".join(str(c["page"]) for c in hits), round(times[-1], 2), "", ""])
        print(r["id"], round(times[-1], 1), "s")
with urllib.request.urlopen(rag.OLLAMA + "/api/ps") as res:
    mem = sum(m["size"] for m in json.load(res)["models"]) / 1e9
print(f"Saved {a.out}. Questions: {len(rows)}. Average time: {sum(times)/len(times):.2f}s. Model memory: {mem:.2f} GB")
