# Воспроизведение расчётов и отчёта.
PY ?= python3

.PHONY: help data analyze tune final report notes all clean

help:
	@echo "make data     — скачать телеметрию EuRoC (9 МБ, с проверкой sha256)"
	@echo "make analyze  — разведочный анализ, PSD, дрейф            (~15 с)"
	@echo "make tune     — подбор параметров, 100 конфигураций       (~8 мин)"
	@echo "make final    — финальные прогоны, метрики, рисунки       (~2 мин)"
	@echo "make report   — собрать PDF отчёта                        (~30 с)"
	@echo "make notes    — собрать методичку по лекциям              (~20 с)"
	@echo "make all      — всё подряд"
	@echo "make clean    — удалить промежуточные файлы"

data:
	$(PY) src/fetch_data.py

analyze:
	$(PY) src/analyze.py

tune:
	$(PY) src/tune.py

final:
	$(PY) src/run_final.py

report:
	$(PY) src/report_simple.py

notes:
	$(PY) src/make_notes.py

all: data analyze tune final report

clean:
	rm -f results/*.npz report/*.html notes/*.html
	rm -rf report/pv src/__pycache__
