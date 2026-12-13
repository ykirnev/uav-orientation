"""Сборка итогового PDF."""
import os, sys

# детерминированная сборка PDF
os.environ.setdefault('SOURCE_DATE_EPOCH', '1797163200')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import report_sections as S
import report_build as B

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

body = (S.title() + S.abstract() + S.toc() + S.sec1() + S.sec2() + S.sec3() +
        S.sec4() + S.sec5() + S.sec6() + S.sec7() +
        S.sec8() + S.sec9() + S.sec10() + S.sec11() + S.appA() + S.appB())

out_pdf = os.path.join(ROOT, 'report', 'UAV_orientation_report_detailed.pdf')
out_html = os.path.join(ROOT, 'report', 'report.html')
B.build(body, out_pdf, out_html)
print('PDF:', out_pdf, os.path.getsize(out_pdf) // 1024, 'KB')
