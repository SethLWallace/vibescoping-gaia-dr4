import re, zipfile
from pathlib import Path

SUB = Path(__file__).resolve().parent / "paper"
tex = (SUB / "main.tex").read_text(encoding="utf-8")


def clean_tex(s):
    s = re.sub(r"(?m)(?<!\\)%.*$", "", s)
    s = re.sub(r"\\(documentclass|usepackage|shorttitle|shortauthors|affiliation|email|label|includegraphics|centering)(\[[^\]]*\])?\{[^}]*\}", " ", s)
    s = re.sub(r"\\author(\[[^\]]*\])?\{[^}]*\}", " ", s)
    s = re.sub(r"\\(begin|end)\{[^}]*\}(\[[^\]]*\])?", " ", s)
    s = re.sub(r"\\bibitem(\[[^\]]*\])?\{[^}]*\}", " ", s)
    s = re.sub(r"\\(textit|textbf|texttt|emph|mathrm|mathbf|url|cite[pt]?|ref|section|title|caption|keywords)\{([^}]*)\}", r" \2 ", s)
    s = re.sub(r"\\[a-zA-Z]+", " ", s)
    s = re.sub(r"[{}~$^_&\\]", " ", s)
    s = re.sub(r"--+", " ", s)
    return s


def count_tex_words(s):
    c = clean_tex(s)
    ws = len([w for w in re.split(r"\s+", c.strip()) if re.search(r"[A-Za-z0-9]", w)])
    strict = len(re.findall(r"[A-Za-z0-9]+(?:\.[0-9]+)?", c))
    return ws, strict


m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
m_title = re.search(r"\\title\{([^}]*)\}", tex)
after_abs = tex.split(r"\end{abstract}", 1)[1].split(r"\end{document}", 1)[0]
main_part = (m_title.group(1) if m_title else "") + "\n" + after_abs

abs_ws, abs_strict = count_tex_words(m_abs.group(1))
main_ws, main_strict = count_tex_words(main_part)
print(f"Abstract words (TeX-parsed): {abs_ws} / 150  (strict alnum: {abs_strict})")
print(f"Main+Refs words (TeX-parsed): {main_ws} / 1350 (strict alnum: {main_strict})")
print(f"Total words    (TeX-parsed): {abs_ws + main_ws} / 1500 (strict alnum: {abs_strict + main_strict})")
assert abs_ws <= 150, f"Abstract exceeds 150 words ({abs_ws})"
assert main_ws <= 1350, f"Main text exceeds 1350 words ({main_ws})"

try:
    import pypdf
    r = pypdf.PdfReader(str(SUB / "fig1_paper1_rnaas.pdf"))
    ft = "\n".join((p.extract_text() or "") for p in r.pages)
    fig_ws = len(ft.split())
    print(f"Figure 1 embedded PDF text:  {fig_ws} words (Main strict + Fig1 = {main_strict + fig_ws} / 1350)")
except Exception:
    pass

zp = SUB / "rnaas_paper1_submission.zip"
with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for fname in ("main.tex", "aastex701.cls", "Orcid-ID.png", "fig1_paper1_rnaas.pdf"):
        zi = zipfile.ZipInfo(filename=fname, date_time=(2026, 12, 4, 0, 0, 0))
        zi.compress_type = zipfile.ZIP_DEFLATED
        zi.external_attr = 0o644 << 16
        zf.writestr(zi, (SUB / fname).read_bytes())
with zipfile.ZipFile(zp, "r") as zf:
    print("ZIP contents:", [(i.filename, i.file_size) for i in zf.infolist()])
