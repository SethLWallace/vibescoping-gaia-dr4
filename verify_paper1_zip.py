import re, zipfile
from pathlib import Path

SUB = Path(__file__).resolve().parent / "paper"
tex = (SUB / "main.tex").read_text(encoding="utf-8")

def count_tex_words(s):
    s = re.sub(r"(?m)(?<!\\)%.*$", "", s)
    s = re.sub(r"\\(documentclass|usepackage|shorttitle|shortauthors|affiliation|email|label|includegraphics|centering)(\[[^\]]*\])?\{[^}]*\}", " ", s)
    s = re.sub(r"\\author(\[[^\]]*\])?\{[^}]*\}", " ", s)
    s = re.sub(r"\\(begin|end)\{[^}]*\}(\[[^\]]*\])?", " ", s)
    s = re.sub(r"\\bibitem(\[[^\]]*\])?\{[^}]*\}", " ", s)
    s = re.sub(r"\\(textit|textbf|texttt|emph|mathrm|mathbf|url|cite[pt]?|ref)\{([^}]*)\}", r" \2 ", s)
    s = re.sub(r"\\[a-zA-Z]+", " ", s)
    s = re.sub(r"[{}~$^_&\\]", " ", s)
    s = re.sub(r"--+", " ", s)
    return len([w for w in re.split(r"\s+", s.strip()) if re.search(r"[A-Za-z0-9]", w)])

m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
m_doc = re.search(r"\\begin\{document\}(.*?)\\end\{document\}", tex, re.S)
print(f"Abstract words (TeX-parsed): {count_tex_words(m_abs.group(1))} / 150  (raw whitespace: {len(m_abs.group(1).split())})")
print(f"Total words    (TeX-parsed): {count_tex_words(m_doc.group(1))} / 1500 (raw whitespace: {len(m_doc.group(1).split())})")

zp = SUB / "rnaas_paper1_submission.zip"
with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    zf.write(SUB / "main.tex", arcname="main.tex")
    zf.write(SUB / "aastex701.cls", arcname="aastex701.cls")
    zf.write(SUB / "orcid-ID.png", arcname="orcid-ID.png")
    zf.write(SUB / "fig1_paper1_rnaas.pdf", arcname="fig1_paper1_rnaas.pdf")
with zipfile.ZipFile(zp, "r") as zf:
    print("ZIP contents:", [(i.filename, i.file_size) for i in zf.infolist()])
