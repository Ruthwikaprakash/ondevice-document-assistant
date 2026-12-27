"""Usage: python score.py results_before.csv   (after filling correct and made_up)"""
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8-sig")))
if any(r["correct(1/0)"] not in ("0", "1") or r["made_up(1/0)"] not in ("0", "1") for r in rows):
    sys.exit("Fill every correct and made_up cell with 1 or 0 first.")
for group in ["easy", "hard", "absent", None]:
    g = [r for r in rows if group in (None, r["type"])]
    if g:
        ok = sum(int(r["correct(1/0)"]) for r in g)
        fake = sum(int(r["made_up(1/0)"]) for r in g)
        print(f"{group or 'ALL':7} accuracy {ok}/{len(g)} ({ok/len(g):.0%})  made up {fake}/{len(g)}")
