"""Pull stdout / text outputs from an executed notebook so we can summarize results."""
import sys
from pathlib import Path
import nbformat

nb_path = Path(sys.argv[1] if len(sys.argv) > 1
               else Path(__file__).resolve().parents[1] / "notebooks" / "01_eda_dataset5.ipynb")

nb = nbformat.read(nb_path, as_version=4)

for i, cell in enumerate(nb.cells):
    if cell.cell_type != "code":
        continue
    texts = []
    for out in cell.get("outputs", []):
        if out.output_type == "stream":
            texts.append(out.text)
        elif out.output_type in ("execute_result", "display_data"):
            data = out.get("data", {})
            if "text/plain" in data:
                texts.append(data["text/plain"])
        elif out.output_type == "error":
            texts.append("ERROR:\n" + "\n".join(out.traceback))
    if texts:
        print(f"\n========== Cell {i} ==========")
        print("".join(texts))
