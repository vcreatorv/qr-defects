# Тип и расположение дефектов QR-кодов

[Статья в PDF](article.pdf) · [Исходник LaTeX](article.tex) · [QR Defects на Hugging Face](https://huggingface.co/datasets/vcreatorv/qr-defects) · [Разметка и данные](research/DATA.md) · [Результаты](research/summary.csv)

Статья собрана по шаблону https://github.com/sadekovlar/misis-article-latex. Для сборки из корня выполните `tectonic article.tex`. Использованы Times New Roman и Courier New. Класс оригинальный. Сценарий GitHub Actions оставляет сборку статьи из исходного шаблона и не собирает демонстрационный пример.

## Что можно проверить без скачивания моделей

В каталоге research выполните `python verify.py` и `python checks.py` в Python 3.12 с NumPy 2.3.5. Первая программа проверяет объёмы выборок и сводные показатели таблиц I–VIII по журналам. Вторая пересчитывает парные сравнения и интервалы. Повторные выборки группируются по сообщению. Не используйте кадры одного сообщения как независимые наблюдения.

В основной серии доля верных ответов OpenCV равна 2163/4200, с координатами QRDet – 4000/4200. После успешного обнаружения было 639 отказов, 441 устраняется эталонными углами, 198 требуют смены способа чтения в данном сравнении. Это разные проверки. Отказы в остальных кадрах включают и пропуски детектора.

## Состав данных

Описание разметки находится в research/DATA.md. Точные предсказания рамок сохранены в boxes.csv, измерения по каждому кадру – в results.csv, сводка основной серии – в summary.csv. decoded.csv хранит прямые результаты до сопоставления с QRDet. Значение 1 в колонках чтения означает точное совпадение, 0 – любой другой исход. В таблицах с суффиксом wrong единица означает непустую ошибочную строку. В refine.csv первые 800 строк относятся к angle, следующие 4200 – к основной серии. Для label используется отдельный refine.csv. Файлы independent.csv содержат результаты ZXing-C++ на сериях с поворотом.

## Воспроизведение

Все последующие команды выполняются из research. Программы перезаписывают одноимённые журналы при повторном запуске. Для сравнения с исходным прогоном распакуйте вторую копию. Две виртуальные среды разделяют сборки OpenCV. Команды приведены для macOS или Linux.

```bash
python3.12 -m venv .cv
python3.12 -m venv .net
.cv/bin/python -m pip install -r requirements-cv.txt
.net/bin/python -m pip install -r requirements-net.txt
.cv/bin/python get_models.py
.cv/bin/python generate.py
.cv/bin/python decode.py
.net/bin/python yolo.py
.cv/bin/python analyze.py
.cv/bin/python checks.py
.cv/bin/python angle.py
.cv/bin/python labels.py
.cv/bin/python holdout.py
.net/bin/python yolo.py --angle
.net/bin/python yolo.py --label
.net/bin/python yolo.py --holdout
.cv/bin/python angle_results.py
.cv/bin/python angle_results.py --label
.cv/bin/python refine.py
.cv/bin/python refine.py --label
.cv/bin/python extra.py
.cv/bin/python validate.py
.cv/bin/python verify.py
.cv/bin/python figures.py
.cv/bin/python diagrams.py
```

Для генерации рисунков на системе без Times New Roman задайте переменную QR_FONT с путём к файлу TTF с кириллицей. Готовые рисунки уже лежат в figures. Веса сторонних моделей не включены. Загрузчик проверяет контрольные суммы. Для повторного инференса использовался CPU, для QRDet – четыре потока. Между версиями библиотек и платформами возможны различия в округлении. Веса и исходные библиотеки распространяются по условиям их авторов.

Правило чередования способов чтения моделируется по ответам на одних и тех же изображениях. В validate.py обе ветви вычисляются для сравнения. Когда первая строка непустая, в последовательном режиме она принимается независимо от совпадения с эталоном. Время выполнения и пропускная способность не измерялись.
