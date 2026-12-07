"""
modules/correlation/latex_export.py
-----------------------------------
LaTeX export shared by the publication figures: a standalone .tex that contains
the figure as PGF code and compiles on its own with pdflatex (Latin Modern), and
an optional pdflatex compilation of that .tex into the figure's PDF.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Union

TEX_WRAPPER = (
    "\\documentclass[border=2pt]{standalone}\n"
    "\\usepackage{pgf}\n\\usepackage{lmodern}\n"
    "\\def\\mathdefault#1{#1}\n"
    "\\everymath=\\expandafter{\\the\\everymath\\displaystyle}\n"
    "\\begin{document}\n%s\\end{document}\n")


def write_standalone_tex(fig, tex_path: Union[str, Path]) -> Path:
    """Write ``tex_path``: the standalone wrapper with the figure's PGF code inlined."""
    tex_path = Path(tex_path)
    with tempfile.TemporaryDirectory() as tmp:
        pgf = Path(tmp) / "figure.pgf"
        fig.savefig(str(pgf), bbox_inches="tight")
        lines = pgf.read_text(encoding="utf-8").split("\n")
    i = 0
    while i < len(lines) and lines[i].startswith("%%"):      # matplotlib's header comments
        i += 1
    body = ("% Figure drawn with the matplotlib PGF backend (inlined).\n"
            + "\n".join(lines[i:]).rstrip("\n") + "\n")
    tex_path.write_text(TEX_WRAPPER % body, encoding="utf-8", newline="\n")
    return tex_path


def compile_tex_to_pdf(tex_path: Union[str, Path], pdf_path: Optional[Union[str, Path]] = None,
                       timeout_s: float = 900.0) -> bool:
    """Compile ``tex_path`` with pdflatex in a temporary folder and copy the result to
    ``pdf_path`` (default: the .pdf next to the .tex). False when pdflatex is not
    installed or the compilation fails (the existing PDF is then left untouched)."""
    exe = shutil.which("pdflatex")
    if not exe:
        return False
    tex_path = Path(tex_path)
    pdf_path = Path(pdf_path) if pdf_path else tex_path.with_suffix(".pdf")
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy2(tex_path, Path(tmp) / tex_path.name)
        try:
            r = subprocess.run([exe, "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
                               cwd=tmp, capture_output=True, text=True, timeout=timeout_s)
        except Exception:
            return False
        out = Path(tmp) / tex_path.with_suffix(".pdf").name
        if r.returncode != 0 or not out.exists():
            return False
        shutil.copy2(out, pdf_path)
    return True


__all__ = ["TEX_WRAPPER", "write_standalone_tex", "compile_tex_to_pdf"]
