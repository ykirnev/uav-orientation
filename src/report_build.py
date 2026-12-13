"""Сборка PDF-отчёта: HTML + CSS -> WeasyPrint."""
import hashlib, json, os, re, struct
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
FIG = os.path.join(ROOT, 'report', 'fig')
EQD = os.path.join(FIG, 'eq')
os.makedirs(EQD, exist_ok=True)

plt.rcParams['mathtext.fontset'] = 'dejavuserif'

J = {}


def load(name):
    if name not in J:
        with open(os.path.join(RES, name), encoding='utf-8') as f:
            J[name] = json.load(f)
    return J[name]


def _png_size(path):
    with open(path, 'rb') as f:
        head = f.read(33)
    assert head[:8] == b'\x89PNG\r\n\x1a\n'
    w, h = struct.unpack('>II', head[16:24])
    return w, h


DPI = 400.0


def _fixlatex(latex):
    """Нормализация: двойные слэши, tfrac->frac, le->leq, boldsymbol -> {..}."""
    BS = chr(92)
    latex = latex.replace(BS + BS, BS)
    latex = latex.replace(BS + 'tfrac', BS + 'frac').replace(BS + 'dfrac', BS + 'frac')
    latex = latex.replace(BS + 'big|', '|').replace(BS + 'Big|', '|')
    latex = latex.replace(BS + 'big(', '(').replace(BS + 'big)', ')')
    latex = latex.replace(BS + '!', '')
    latex = re.sub(re.escape(BS) + r'frac([0-9])([0-9])',
                   lambda m: BS + 'frac{' + m.group(1) + '}{' + m.group(2) + '}', latex)
    latex = re.sub(re.escape(BS) + r'le(?![a-zA-Z])', lambda m: BS + 'leq', latex)
    latex = re.sub(re.escape(BS) + r'boldsymbol' + re.escape(BS) + r'([A-Za-z]+)',
                   lambda m: BS + 'boldsymbol{' + BS + m.group(1) + '}', latex)
    return latex


def eq(latex, fs=12.6, label=None):
    """Рендер формулы mathtext -> PNG, возврат HTML-блока."""
    latex = _fixlatex(latex)
    key = hashlib.md5((latex + str(fs) + str(DPI)).encode()).hexdigest()[:16]
    path = os.path.join(EQD, key + '.png')
    if not os.path.exists(path):
        fig = plt.figure(figsize=(0.01, 0.01))
        fig.text(0, 0, '$%s$' % latex, fontsize=fs)
        fig.savefig(path, dpi=DPI, bbox_inches='tight', pad_inches=0.04,
                    transparent=True)
        plt.close(fig)
    w, h = _png_size(path)
    wpt, hpt = w / DPI * 72.0, h / DPI * 72.0
    maxw = 470.0
    if wpt > maxw:
        hpt *= maxw / wpt
        wpt = maxw
    return ('<div class="eq"><img src="%s" alt="%s" style="width:%.2fpt;height:%.2fpt">%s</div>'
            % (os.path.relpath(path, os.path.join(ROOT, 'report')),
               label or '', wpt, hpt,
               ('<span class="eqno">(%s)</span>' % label) if label else ''))


def _inline_img(latex, fs=7.5):
    latex = _fixlatex(latex)
    key = hashlib.md5(('I' + latex + str(fs) + str(DPI)).encode()).hexdigest()[:16]
    path = os.path.join(EQD, key + '.png')
    if not os.path.exists(path):
        fg = plt.figure(figsize=(0.01, 0.01))
        fg.text(0, 0, '$%s$' % latex, fontsize=fs)
        fg.savefig(path, dpi=DPI, bbox_inches='tight', pad_inches=0.02, transparent=True)
        plt.close(fg)
    w, h = _png_size(path)
    return path, w / DPI * 72.0, h / DPI * 72.0


SIMPLE_INLINE_FS = {'fs': 7.5}


def inline(html, fs=7.5):
    """Заменяет $...$ на изображения формул, вписанные по размеру шрифта."""
    def repl(m):
        path, w, h = _inline_img(m.group(1), fs)
        rel = os.path.relpath(path, os.path.join(ROOT, 'report'))
        return ('<img class="ieq" src="%s" style="width:%.2fpt;height:%.2fpt">'
                % (rel, w, h))
    return re.sub(r'\$(.+?)\$', repl, html, flags=re.S)


def fig(name, caption, width='100%'):
    src = os.path.join('fig', name + '.png')
    return ('<figure><img src="%s" style="width:%s">'
            '<figcaption>%s</figcaption></figure>' % (src, width, caption))


def mat(rows, label=None):
    cells = ''.join('<tr>' + ''.join('<td>%s</td>' % c for c in r) + '</tr>'
                    for r in rows)
    return ('<div class="eq"><table class="matrix">%s</table>%s</div>'
            % (cells, ('<span class="eqno">(%s)</span>' % label) if label else ''))


def table(headers, rows, cls='', colfmt=None):
    h = ''.join('<th>%s</th>' % x for x in headers)
    body = ''
    for r in rows:
        tds = ''
        for i, cell in enumerate(r):
            tds += '<td>%s</td>' % cell
        body += '<tr>%s</tr>' % tds
    return ('<table class="%s"><thead><tr>%s</tr></thead><tbody>%s</tbody></table>'
            % (cls, h, body))


CSS = """
@page {
  size: A4; margin: 17mm 15mm 16mm 15mm;
  @bottom-center { content: counter(page); font-family: "DejaVu Serif", serif;
                   font-size: 8pt; color: #666; }
  @top-right { content: "Определение ориентации БПЛА по данным гироскопа и акселерометра";
               font-family: "DejaVu Sans", sans-serif; font-size: 7pt; color: #999; }
}
@page :first { @top-right { content: ""; } @bottom-center { content: ""; } }
html { font-family: "DejaVu Serif", serif; font-size: 9.3pt; line-height: 1.42;
       color: #111; }
p { margin: 0 0 5.5pt 0; text-align: justify; hyphens: auto; }
h1, h2, h3, h4 { font-family: "DejaVu Sans", sans-serif; color: #17365d;
                 line-height: 1.25; }
h2 { font-size: 14pt; margin: 14pt 0 8pt 0; padding-bottom: 3pt;
     border-bottom: 1.2pt solid #17365d; break-before: auto; break-after: avoid; }
h2.nobreak { break-before: auto; }
h2#abs { break-before: page; }
h2#sa, h2#sb { break-before: page; }
h3 { font-size: 11pt; margin: 11pt 0 4pt 0; }
h4 { font-size: 9.6pt; margin: 8pt 0 3pt 0; color: #2e5496; }
ul, ol { margin: 0 0 5.5pt 0; padding-left: 14pt; }
li { margin-bottom: 2pt; text-align: justify; }
.eq { text-align: center; margin: 7pt 0 7pt 0; position: relative; }
.eq img { max-width: 92%; }
img.ieq { vertical-align: -0.12em; }
.eqno { position: absolute; right: 0; top: 50%; transform: translateY(-50%);
        font-size: 8.5pt; color: #333; }
figure { margin: 7pt 0 8pt 0; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; }
figcaption { font-family: "DejaVu Sans", sans-serif; font-size: 7.8pt;
             color: #333; margin-top: 3pt; text-align: center; line-height: 1.3; }
table { width: 100%; border-collapse: collapse; font-family: "DejaVu Sans", sans-serif;
        font-size: 7.9pt; margin: 5pt 0 8pt 0; break-inside: avoid; }
th { background: #dce6f2; border: 0.5pt solid #9aa7b8; padding: 2.6pt 3pt;
     text-align: center; font-weight: bold; }
td { border: 0.5pt solid #b7c2d0; padding: 2.2pt 3pt; text-align: center; }
td.l, th.l { text-align: left; }
tbody tr:nth-child(even) { background: #f5f7fa; }
table.wide { font-size: 7.5pt; }
.note { background: #eef3fa; border-left: 2.5pt solid #2e5496; padding: 6pt 8pt;
        margin: 7pt 0; font-size: 8.7pt; }
.warn { background: #fdf1e7; border-left: 2.5pt solid #c55a11; padding: 6pt 8pt;
        margin: 7pt 0; font-size: 8.7pt; }
.key { background: #eef7ee; border-left: 2.5pt solid #38761d; padding: 6pt 8pt;
       margin: 7pt 0; font-size: 8.7pt; }
.note p, .warn p, .key p { margin-bottom: 3pt; }
code, .mono { font-family: "DejaVu Sans Mono", monospace; font-size: 7.9pt; }
pre { font-family: "DejaVu Sans Mono", monospace; font-size: 7.1pt;
      background: #f7f7f7; border: 0.4pt solid #ddd; padding: 5pt 6pt;
      line-height: 1.3; white-space: pre-wrap; margin: 5pt 0 7pt 0; }
.title-page { text-align: center; padding-top: 40mm; }
.title-page .org { font-family: "DejaVu Sans", sans-serif; font-size: 10pt;
                   color: #444; letter-spacing: 0.4pt; }
.title-page h1 { font-size: 21pt; margin: 16mm 0 4mm 0; line-height: 1.25; }
.title-page .sub { font-family: "DejaVu Sans", sans-serif; font-size: 11.5pt;
                   color: #2e5496; margin-bottom: 20mm; }
.title-page .meta { font-size: 9.2pt; color: #222; width: auto; margin: 0 auto; }
.title-page .meta td { border: none; text-align: left; padding: 2pt 6pt; }
.title-page .meta td:first-child { white-space: nowrap; padding-right: 14pt; }
.title-page .meta tbody tr:nth-child(even) { background: transparent; }
.abs { font-size: 8.8pt; }
.toc { font-family: "DejaVu Sans", sans-serif; font-size: 9pt; }
.toc a { color: #111; text-decoration: none; }
.toc li { margin-bottom: 3.5pt; text-align: left; }
.toc li a::after { content: leader('.') target-counter(attr(href), page);
                   font-size: 8.5pt; color: #555; }
.toc ol { list-style: none; padding-left: 0; }
.toc ol ol { padding-left: 14pt; font-size: 8.4pt; }
table.matrix { display: inline-table; width: auto; border-left: 1.1pt solid #111;
  border-right: 1.1pt solid #111; border-collapse: collapse; font-size: 9pt;
  margin: 0; }
table.matrix td { border: none; padding: 0.8pt 7pt; text-align: center;
  background: none; font-family: "DejaVu Serif", serif; }
table.matrix tbody tr:nth-child(even) { background: none; }
.two { display: flex; gap: 8pt; }
.two > div { flex: 1; }
.small { font-size: 8.3pt; }
.center { text-align: center; }
.refs { font-size: 8.4pt; }
.refs li { margin-bottom: 4pt; text-align: left; }
"""


def build(body, out_pdf, out_html, css=None):
    body = inline(body, fs=SIMPLE_INLINE_FS.get('fs', 7.5))
    html = ('<!DOCTYPE html><html lang="ru"><head><meta charset="utf-8">'
            '<title>Определение ориентации БПЛА</title><style>%s</style></head>'
            '<body>%s</body></html>' % (css or CSS, body))
    with open(out_html, 'w', encoding='utf-8') as f:
        f.write(html)
    from weasyprint import HTML
    # base_url задаётся относительным, чтобы PDF не зависел от каталога сборки
    here = os.path.join(ROOT, 'report')
    cwd = os.getcwd()
    os.chdir(here)
    try:
        HTML(string=html, base_url='.').write_pdf(out_pdf)
    finally:
        os.chdir(cwd)
    return out_pdf
