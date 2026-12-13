"""Everything a project has tried, in one searchable file. Check here before starting a new idea.

  python -m evallab.ledger --file ledger.json list
  python -m evallab.ledger --file ledger.json search texture density     entries that mention any of the words
  python -m evallab.ledger --file ledger.json show E03
  python -m evallab.ledger --file ledger.json held                       what has held up
  python -m evallab.ledger --file ledger.json add                        add an entry (asks for each field)

Negative results are entries too. The "lesson" field is the reason to keep them.
"""
import argparse
import datetime
import json
import os

FIELDS = ["id", "date", "goal", "idea", "data", "verdict", "numbers", "lesson", "keywords"]


def load(path):
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else []


def save(path, entries):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=1, ensure_ascii=False)


def search(entries, words):
    """Entries mentioning any of the words, most mentions first."""
    words = [w.lower() for w in words]
    hits = []
    for e in entries:
        text = " ".join(str(e.get(k, "")) for k in FIELDS).lower()
        n = sum(text.count(w) for w in words)
        if n:
            hits.append((n, e))
    return [e for _, e in sorted(hits, key=lambda t: -t[0])]


def next_id(entries):
    return "E%02d" % (max((int(e["id"][1:]) for e in entries), default=0) + 1)


def line(e):
    return f"{e['id']}  {e['date']}  [{e['verdict'][:34]:34s}]  {e['idea'][:92]}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", default="ledger.json")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list").add_argument("--goal")
    sub.add_parser("search").add_argument("words", nargs="+")
    sub.add_parser("show").add_argument("id")
    sub.add_parser("held")
    sub.add_parser("add")
    x = ap.parse_args(argv)
    entries = load(x.file)
    if x.cmd == "list":
        rows = [e for e in entries if not x.goal or x.goal.lower() in e["goal"].lower()]
        for e in rows:
            print(line(e))
        print(f"\n{len(rows)} entries.")
    elif x.cmd == "search":
        found = search(entries, x.words)
        if not found:
            print("Nothing in the ledger mentions these words. It may be new, or tried under another name: try broader words.")
        for e in found:
            print(line(e))
            print(f"      numbers: {e['numbers'][:150]}")
            print(f"      lesson:  {e['lesson'][:150]}")
    elif x.cmd == "show":
        match = [e for e in entries if e["id"].lower() == x.id.lower()]
        print("\n".join(f"  {k:9s} {match[0][k]}" for k in FIELDS) if match else "no such entry")
    elif x.cmd == "held":
        for e in entries:
            if e["verdict"].upper().startswith("HELD"):
                print(line(e))
                print(f"      {e['numbers']}")
    elif x.cmd == "add":
        e = {"id": next_id(entries), "date": datetime.date.today().isoformat()}
        for k in FIELDS[2:]:
            e[k] = input(f"{k}: ").strip()
        entries.append(e)
        save(x.file, entries)
        print("added", e["id"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
