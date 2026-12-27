"""Turns train.py (cells marked with # %%) and compare_vectors.py into notebook.ipynb."""
import json
import re
from pathlib import Path

here = Path(__file__).parent
source = (here / "train.py").read_text(encoding="utf-8")
source += "\n# %% [markdown]\n# ## Vector representations\n\n# %%\n"
source += (here / "compare_vectors.py").read_text(encoding="utf-8")
cells = []
for marker, body in re.findall(r"^# %%( \[markdown\])?\n(.*?)(?=^# %%|\Z)", source, re.S | re.M):
    body = body.strip()
    if marker:
        body = "\n".join(line[2:] for line in body.splitlines())
        cells.append({"cell_type": "markdown", "metadata": {}, "source": body.splitlines(True)})
    else:
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                      "outputs": [], "source": body.splitlines(True)})

notebook = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}}
(here.parent / "notebook.ipynb").write_text(json.dumps(notebook, indent=1), encoding="utf-8")
print(len(cells), "cells")
