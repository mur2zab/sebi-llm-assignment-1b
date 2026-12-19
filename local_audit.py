"""Offline assignment audit and read-only local dataset explorer. No GPU required."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read_json(name: str, root: Path = ROOT):
    return json.loads((root / name).read_text(encoding="utf-8"))


def read_jsonl(name: str, root: Path = ROOT):
    return [json.loads(line) for line in (root / name).read_text(encoding="utf-8").splitlines() if line.strip()]


def build_report(root: Path = ROOT) -> dict:
    rows = read_jsonl("instruction_dataset.jsonl", root)
    train = read_jsonl("train_dataset.jsonl", root)
    evaluation = read_jsonl("eval_dataset.jsonl", root)
    annotated = read_json("instruction_dataset_annotated.json", root)
    stats = read_json("corpus_stats.json", root)
    corpus = {p.stem: p.read_text(encoding="utf-8") for p in sorted((root / "domain_corpus").glob("*.txt"))}
    marked_pages = sum(len(re.findall(r"^--- Page \d+ ---$", text, re.MULTILINE)) for text in corpus.values())
    key = lambda row: (row["instruction"], row["response"])
    words = [len(row["response"].split()) for row in rows]
    prefixes = Counter(" ".join(re.findall(r"[a-z0-9]+", row["instruction"].lower())[:2]) for row in rows)
    annotations = [(r["instruction"], r["response"]) for r in annotated]
    checks = {
        "At least 40 pairs": len(rows) >= 40,
        "Strict JSONL fields": all(set(r) == {"instruction", "response"} for r in rows),
        "Unique instructions": len({r["instruction"].strip().casefold() for r in rows}) == len(rows),
        "Responses at least 30 words": bool(words) and min(words) >= 30,
        "No two-word prefix over 20%": bool(rows) and max(prefixes.values()) / len(rows) <= 0.2,
        "Train/eval partition matches dataset": Counter(map(key, train + evaluation)) == Counter(map(key, rows)),
        "No instruction shared across splits": not ({r["instruction"] for r in train} & {r["instruction"] for r in evaluation}),
        "Annotations match dataset in order": annotations == list(map(key, rows)),
        "All annotated sources exist": all(r["source_doc"] in corpus for r in annotated),
        "At least 5 corpus files": len(corpus) >= 5,
        "Reported cleaned pages at least 300": stats["stage_stats"][-1]["total_pages"] >= 300,
        "Page markers match reported cleaned pages": marked_pages == stats["stage_stats"][-1]["total_pages"],
    }
    return {
        "checks": checks,
        "metrics": {
            "pairs": len(rows), "train": len(train), "eval": len(evaluation),
            "documents": len(corpus), "reported_pages": stats["stage_stats"][-1]["total_pages"],
            "marked_pages": marked_pages,
            "mean_response_words": round(sum(words) / len(words), 2) if words else 0,
            "min_response_words": min(words, default=0),
        },
        "by_document": dict(Counter(r["source_doc"] for r in annotated)),
        "by_type": dict(Counter(r["question_type"] for r in annotated)),
        "flagged_prefixes": {p: n for p, n in prefixes.items() if rows and n / len(rows) > 0.2},
        "pairs": annotated,
        "corpus_files": sorted(corpus),
    }


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SEBI assignment audit</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f8;color:#192639;font:16px/1.5 system-ui,sans-serif}
main{max-width:1100px;margin:auto;padding:32px 22px}h1,h2{line-height:1.2}h1{margin:6px 0}
small,.muted{color:#526477}.eyebrow{color:#21675e;font-weight:700;letter-spacing:.12em;font-size:12px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:12px;margin:22px 0}
.card,article,section{background:white;border:1px solid #dce3eb;border-radius:12px;padding:16px}
.card strong{font-size:27px;display:block}.columns{display:grid;grid-template-columns:1fr 1fr;gap:14px}
ul{padding-left:22px}.pass{color:#17634d}.fail{color:#a32222}
input,select{font:inherit;padding:9px;border:1px solid #bdc9d6;border-radius:8px;background:white;max-width:100%}
.filters{display:flex;gap:8px;flex-wrap:wrap;margin:14px 0}.filters input{flex:1;min-width:150px}
article{margin:10px 0}article p{margin:8px 0} @media(max-width:650px){.columns{grid-template-columns:1fr}}
</style><main><div class="eyebrow">ASSIGNMENT 1B · LOCAL REVIEW</div>
<h1>SEBI dataset audit</h1><p class="muted">Live checks of repository files. GPU training and regulatory accuracy require separate review.</p>
<div class="grid" id="metrics"></div><div class="columns"><section><h2>Quality checks</h2><ul id="checks"></ul></section>
<section><h2>Coverage</h2><h3>Source documents</h3><ul id="docs"></ul><h3>Question types</h3><ul id="types"></ul></section></div>
<h2>Instruction pairs</h2><div class="filters"><input id="search" placeholder="Search questions or answers" aria-label="Search pairs">
<select id="doc" aria-label="Source document"><option value="">All documents</option></select>
<select id="type" aria-label="Question type"><option value="">All types</option></select></div>
<p class="muted" id="count"></p><div id="pairs"></div></main>
<script>
const el=id=>document.getElementById(id);
function node(tag,txt,cls){const n=document.createElement(tag);n.textContent=txt;if(cls)n.className=cls;return n}
function list(id,entries){for(const text of entries)el(id).append(node('li',text))}
function options(id,keys){for(const k of keys){const n=node('option',k);n.value=k;el(id).append(n)}}
fetch('/api/report').then(r=>r.json()).then(d=>{
const m=d.metrics;
for(const [label,val] of [['Pairs',m.pairs],['Train / eval',m.train+' / '+m.eval],['Documents',m.documents],['Reported pages',m.reported_pages],['Mean answer words',m.mean_response_words]]){
const n=node('div','','card');n.append(node('strong',val),node('span',label));el('metrics').append(n)}
for(const [k,v] of Object.entries(d.checks))el('checks').append(node('li',(v?'PASS · ':'FAIL · ')+k,v?'pass':'fail'));
list('docs',Object.entries(d.by_document).map(([k,v])=>k+' · '+v));
list('types',Object.entries(d.by_type).map(([k,v])=>k+' · '+v));
options('doc',Object.keys(d.by_document));options('type',Object.keys(d.by_type));
function render(){const q=el('search').value.toLowerCase(),doc=el('doc').value,type=el('type').value;
const rows=d.pairs.filter(r=>(!doc||r.source_doc===doc)&&(!type||r.question_type===type)&&(r.instruction+' '+r.response).toLowerCase().includes(q));
el('pairs').replaceChildren();el('count').textContent=rows.length+' of '+d.pairs.length+' pairs';
for(const r of rows){const a=node('article','');a.append(node('small',r.source_doc+' · '+r.question_type),node('h3',r.instruction),node('p',r.response));el('pairs').append(a)}}
el('search').addEventListener('input',render);el('doc').addEventListener('change',render);el('type').addEventListener('change',render);render();
}).catch(()=>{el('count').textContent='Could not load the local audit report.'});
</script></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            body, content_type = PAGE.encode(), "text/html; charset=utf-8"
        elif self.path == "/api/report":
            body = json.dumps(build_report(), ensure_ascii=False).encode()
            content_type = "application/json; charset=utf-8"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--check", action="store_true", help="Print checks and exit")
    args = parser.parse_args()
    report = build_report()
    if args.check:
        print(json.dumps({k: report[k] for k in ("metrics", "checks", "flagged_prefixes")}, indent=2))
        raise SystemExit(0 if all(report["checks"].values()) else 1)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Local audit: http://127.0.0.1:{server.server_port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
