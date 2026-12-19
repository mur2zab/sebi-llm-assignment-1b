"""Export an executed assignment notebook to HTML after checking for errors."""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    args = parser.parse_args()
    notebook = json.loads(args.notebook.read_text(encoding="utf-8"))
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    errors = [out for cell in code for out in cell.get("outputs", []) if out.get("output_type") == "error"]
    if errors:
        raise SystemExit(f"Notebook contains {len(errors)} error output(s). Resolve them before export.")
    if not any(cell.get("outputs") for cell in code):
        raise SystemExit("Notebook has no saved outputs. Execute it and save the results first.")
    subprocess.run([sys.executable, "-m", "nbconvert", "--to", "html", str(args.notebook)], check=True)
    print(f"Exported {args.notebook.with_suffix('.html')}")


if __name__ == "__main__":
    main()
