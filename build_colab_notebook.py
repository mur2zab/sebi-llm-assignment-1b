"""Build a self-contained Colab copy without changing the source notebook."""
import base64
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILES = [
    "corpus_stats.json", "dataset_audit.json", "instruction_dataset.jsonl",
    "train_dataset.jsonl", "eval_dataset.jsonl",
]


def main():
    paths = [ROOT / name for name in FILES] + sorted((ROOT / "domain_corpus").glob("*.txt"))
    payload = {str(p.relative_to(ROOT)): p.read_text(encoding="utf-8") for p in paths}
    encoded = base64.b64encode(gzip.compress(json.dumps(payload, ensure_ascii=False).encode(), mtime=0)).decode()
    notebook = json.loads((ROOT / "Assignment_1B_SEBI_V3.ipynb").read_text())
    bootstrap = (
        "import base64, gzip, json\nfrom pathlib import Path\n"
        f"_data = json.loads(gzip.decompress(base64.b64decode('{encoded}')))\n"
        "for _name, _text in _data.items():\n"
        "    _path = Path(_name)\n"
        "    _path.parent.mkdir(parents=True, exist_ok=True)\n"
        "    _path.write_text(_text, encoding='utf-8')\n"
        "print(f'Prepared {len(_data)} assignment files')\n"
        "del _data\n"
    )
    notebook["cells"].insert(1, {
        "cell_type": "code", "id": "colab-data", "metadata": {"collapsed": True},
        "execution_count": None, "outputs": [], "source": bootstrap.splitlines(keepends=True),
    })
    notebook["metadata"]["accelerator"] = "GPU"
    notebook["metadata"]["colab"] = {"name": "Assignment_1B_Colab_v2.ipynb", "provenance": []}
    out = ROOT / "Assignment_1B_Colab_v2.ipynb"
    out.write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Built {out.name} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
