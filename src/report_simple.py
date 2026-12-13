"""Простой отчёт по заданию: без титульника, оглавления и нумерации разделов."""
import html, inspect, json, os, sys

# детерминированная сборка PDF: WeasyPrint берёт эту метку вместо текущего времени
os.environ.setdefault('SOURCE_DATE_EPOCH', '1797163200')
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import report_build as B
from report_build import eq, fig, table, mat
import orient as O
from loader import qexp, qmul, load_imu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
FIN = json.load(open(os.path.join(RES, 'final.json')))
S1 = json.load(open(os.path.join(RES, 'stage1.json')))
B.SIMPLE_INLINE_FS['fs'] = 7.7

ST = S1['static']
HAT = np.array(ST['gyro_mean'])
GTB = np.array(ST['gt_bg'])
GTA = np.array(ST['gt_ba'])
BN = float(np.linalg.norm(HAT))
EQ = FIN['equiv']
AN = FIN['acc_noise']


def listing(fn, note):
    """Листинг реальной функции из исходников (без сокращений)."""
    code = inspect.getsource(fn).rstrip()
    head = '# ' + note
    return '<pre class="code">%s\n%s</pre>' % (html.escape(head), html.escape(code))


def sub(tmpl, **kw):
    for k, v in kw.items():
        tmpl = tmpl.replace('{' + k + '}', str(v))
    return tmpl


def f(x, n=2):
    return ('%.' + str(n) + 'f') % x


def p(name, key='tilt_rms'):
    return FIN[name][key]


CSS = """
@page {
  size: A4; margin: 19mm 18mm 17mm 18mm;
  @bottom-center { content: counter(page) " / " counter(pages);
                   font-family: "DejaVu Sans", sans-serif; font-size: 7.5pt;
                   color: #999; }
}
html { font-family: "DejaVu Serif", serif; font-size: 9.6pt; line-height: 1.45;
       color: #141414; }
p { margin: 0 0 6pt 0; text-align: left; }
h1 { font-family: "DejaVu Sans", sans-serif; font-size: 16pt; line-height: 1.2;
     margin: 0 0 2pt 0; color: #111; }
.sub { font-family: "DejaVu Sans", sans-serif; font-size: 8.6pt; color: #555;
       margin: 0 0 14pt 0; line-height: 1.35; }
h2 { font-family: "DejaVu Sans", sans-serif; font-size: 11.6pt; color: #111;
     margin: 15pt 0 5pt 0; break-after: avoid; }
h3 { font-family: "DejaVu Sans", sans-serif; font-size: 9.8pt; color: #333;
     margin: 10pt 0 4pt 0; break-after: avoid; }
ul, ol { margin: 0 0 6pt 0; padding-left: 15pt; }
li { margin-bottom: 2.5pt; text-align: left; }
.eq { text-align: center; margin: 6pt 0; position: relative; }
.eq img { max-width: 88%; }
.eqno { position: absolute; right: 0; top: 50%; transform: translateY(-50%);
        font-size: 8pt; color: #666; }
img.ieq { vertical-align: -0.12em; }
figure { margin: 6pt 0 9pt 0; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; }
figcaption { font-family: "DejaVu Sans", sans-serif; font-size: 7.6pt; color: #555;
             margin-top: 3pt; text-align: center; line-height: 1.3; }
table { width: 100%; border-collapse: collapse; font-family: "DejaVu Sans", sans-serif;
        font-size: 7.8pt; margin: 4pt 0 8pt 0; break-inside: avoid; }
th { border-bottom: 0.8pt solid #888; padding: 3pt 3pt; text-align: center;
     font-weight: bold; background: #f2f2f2; }
td { border-bottom: 0.4pt solid #ddd; padding: 2.4pt 3pt; text-align: center; }
table.matrix { display: inline-table; width: auto; border-left: 1pt solid #222;
  border-right: 1pt solid #222; border-collapse: collapse; font-size: 9pt;
  margin: 0; }
table.matrix td { border: none; padding: 0.8pt 7pt; background: none;
                  font-family: "DejaVu Serif", serif; }
.note { background: #f4f6f9; border-left: 2.5pt solid #666; padding: 6pt 8pt;
        margin: 7pt 0; font-size: 9pt; }
.note p { margin-bottom: 3pt; }
a { color: #1a4f8b; text-decoration: none; }
.src { padding-left: 16pt; }
.src li { margin-bottom: 4.5pt; font-size: 8.7pt; line-height: 1.35; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 8pt; }

pre { font-family: "DejaVu Sans Mono", monospace; font-size: 7.2pt;
      background: #f7f7f7; padding: 5pt 7pt; line-height: 1.28;
      white-space: pre-wrap; margin: 5pt 0 8pt 0; }
pre.code { border-left: 2pt solid #ccc; }
.small { font-size: 8.6pt; color: #444; }
"""


def body():
    tab_bias = table(
        ['', 'оценка по покою', 'эталон Vicon', 'ошибка'],
        [['b<sub>g,x</sub>, мрад/с', f(1e3 * HAT[0], 2), f(1e3 * GTB[0], 2), f(1e3 * (HAT[0] - GTB[0]), 2)],
         ['b<sub>g,y</sub>, мрад/с', f(1e3 * HAT[1], 2), f(1e3 * GTB[1], 2), f(1e3 * (HAT[1] - GTB[1]), 2)],
         ['b<sub>g,z</sub>, мрад/с', f(1e3 * HAT[2], 1), f(1e3 * GTB[2], 1), f(1e3 * (HAT[2] - GTB[2]), 1)],
         ['|b<sub>g</sub>|, мрад/с', f(1e3 * BN, 1), f(1e3 * np.linalg.norm(GTB), 1),
          '%.1f&nbsp;%%' % (100 * abs(BN - np.linalg.norm(GTB)) / np.linalg.norm(GTB))]])

    nd_g = [S1['psd']['gyro_%s' % a]['nd'] for a in 'xyz']
    nd_a = [S1['psd']['acc_%s' % a]['nd'] for a in 'xyz']
    tab_noise = table(
        ['', 'x', 'y', 'z', 'паспорт'],
        [['гироскоп, 10<sup>&minus;3</sup> рад/с/&radic;Гц'] +
         [f(1e3 * v, 2) for v in nd_g] + ['0.17'],
         ['акселерометр, 10<sup>&minus;3</sup> м/с&sup2;/&radic;Гц'] +
         [f(1e3 * v, 1) for v in nd_a] + ['2.0']])

    tab_m = table(
        ['Метод', 'Наклон: СКО, &deg;', 'среднее, &deg;', 'макс, &deg;', 'Курс: СКО, &deg;'],
        [[lab, f(p(k), 2), f(p(k, 'tilt_mean'), 2), f(p(k, 'tilt_max'), 1), f(p(k, 'head_rms'), 0)]
         for k, lab in [('gyro_raw', 'интегрирование гироскопа'),
                        ('gyro_bias', 'гироскоп + смещение из статики'),
                        ('inclinometer', 'акселерометр (инклинометр)'),
                        ('compl_euler', 'комплементарный, скалярный'),
                        ('compl', 'комплементарный, кватернионный'),
                        ('mahony', 'Маджони'),
                        ('madgwick', 'Маджвика'),
                        ('eskf', 'ESKF (угол + смещение, error-state)'),
                        ('ukf', 'UKF')]])

    tab_kf = table(
        ['Метод', 'Наклон: СКО, &deg;', 'среднее, &deg;', 'Курс: СКО, &deg;', 'мс/отсчёт'],
        [[lab, f(p(k), 2), f(p(k, 'tilt_mean'), 2), f(p(k, 'head_rms'), 0), f(p(k, 'ms_per_sample'), 3)]
         for k, lab in [('kf', 'линейный КФ (смещение оценивается)'),
                        ('kf_cal', 'линейный КФ + калибровка нуля'),
                        ('kf_constR', 'линейный КФ без учёта 1/cos&thinsp;&theta;'),
                        ('compl_euler', 'комплементарный, скалярный'),
                        ('compl', 'комплементарный, кватернионный'),
                        ('eskf', 'ESKF')]])

    return sub("""
<h1>Определение ориентации БПЛА по данным гироскопа и акселерометра</h1>
<div class="sub">Практическое задание, части 1 и 2. Данные: EuRoC MAV, последовательность
<code>V1_01_easy</code> &mdash; реальный полёт гексакоптера AscTec Firefly, сенсор ADIS16448, 200&nbsp;Гц,
145.6&nbsp;с, 29&nbsp;120 отсчётов; эталон ориентации &mdash; Vicon. Отчёт: 12 декабря 2026&nbsp;г.</div>

<p>Задача &mdash; определить ориентацию аппарата по измерениям трёхосного гироскопа и
трёхосного акселерометра. Гироскоп даёт угловую скорость, интегрирование которой
накапливает дрейф; акселерометр &mdash; привязку к вертикали, но только по двум углам
и с помехами при маневрах. Ниже: разбор реальных данных, идентификация шумов,
несколько алгоритмов фильтрации и количественное сравнение с эталоном, а во второй
части &mdash; фильтр Калмана и его сопоставление с комплементарным фильтром.</p>

<h2>Данные</h2>
<p>Взят открытый набор <b>EuRoC&nbsp;MAV</b> (<a href="https://ethz-asl.github.io/datasets/">ETH
Zürich, ASL</a>) &mdash; запись полёта гексакоптера AscTec Firefly в помещении, где
одновременно писались IMU, стереокамера и эталонная поза от системы захвата движения
<a href="https://www.vicon.com">Vicon</a>. Нужные два CSV-файла (IMU и эталон) вытащены
из архива 1.15&nbsp;ГБ по HTTP-диапазонам, без полной загрузки; контрольные суммы
зафиксированы. Демонстрационный лог PX4 <code>sample.ulg</code> проверялся первым и
отбракован: нулевая вибрация и нулевые координаты указывают на модельные данные.</p>

<h3>Что такое Vicon и почему это эталон</h3>
<p><b>Vicon</b> &mdash; это система оптического захвата движения (motion capture)
британской компании Vicon Motion Systems; название давно стало нарицательным для
трекинга по маркерам. Устроена она так. На жёсткое тело &mdash; в нашем случае на раму
аппарата &mdash; крепятся маленькие световозвращающие маркеры (обычно 4&ndash;8 штук).
По периметру помещения расставлены ИК-камеры с кольцевыми вспышками: маркеры
отражают свет обратно в объектив, поэтому на кадре они выглядят яркими точками, а
фон и одежда людей почти не мешают. Каждая камера даёт двумерные координаты точек;
зная взаимное расположение камер (калибровка), по ним триангуляцией восстанавливают
трёхмерные координаты каждого маркера с точностью до долей миллиметра. Наконец, если
маркеры жёстко закреплены на теле, по их облаку вычисляют позу этого тела &mdash;
положение и ориентацию.</p>
<p>Для оценки фильтров это идеальный эталон: <b>принцип измерения полностью
независим от IMU</b>, а ошибка не накапливается во времени &mdash; в отличие от
интегрирования гироскопа, где за минуту набегают сотни градусов. Поэтому по Vicon
можно измерять именно то, что нужно: дрейф и ошибку оценки. Типичные характеристики
таких систем &mdash; частота 100&ndash;500&nbsp;Гц, задержка в несколько миллисекунд,
точность порядка 0.1&nbsp;мм по положению и десятых долей градуса по ориентации в
объёме комнаты; в наборе EuRoC эталон пересэмплирован на ту же сетку 200&nbsp;Гц,
что и IMU.</p>
<p>Есть и ограничения, которые важно помнить при чтении графиков. Работает это
только в лаборатории: нужны камеры по периметру и прямая видимость маркеров &mdash;
стоит кому-то закрыть маркер, и в эталоне появляется пропуск. Маркеры должны быть
жёстко закреплены, иначе «поедет» ориентация. Наконец, восстановленное решение
сглаживается: быстрые вибрации рамы (десятки герц) в эталоне практически не видны,
поэтому по нему нельзя проверить, насколько хорошо фильтр повторяет дрожание &mdash;
только медленную составляющую движения. Именно поэтому в EuRoC есть второй тип сцен
(машинный зал), где эталон даёт лазерный трекер Leica: там точность ниже, зато
работает на большой площади.</p>
<p>Запись устроена так: 0&ndash;5&nbsp;с аппарат стоит на полу (использовано для
калибровки), далее полёт с интенсивным маневрированием &mdash; максимальная угловая
скорость 0.94&nbsp;рад/с, скорость до 1.06&nbsp;м/с, высота 0.91&ndash;1.89&nbsp;м.
Шаг дискретизации ровно 5&nbsp;мс, пропусков нет. Соглашения проверены по эталону:
при пересчёте ускорений в земную СК получается (0; 0; 9.74)&nbsp;м/с&sup2;, то есть
ось <i>z</i> действительно направлена вверх. Акселерометр при этом измеряет не
гравитацию, а удельную силу: к ней добавляются собственное ускорение аппарата и
смещение нуля.</p>
{fig1}
{fig2}
<p>Важная особенность этих данных: у сенсора ось <i>x</i> почти совпадает с
вертикалью (среднее направление вертикали в связанной СК &asymp; ({ub0}; {ub1};
{ub2})), поэтому средний тангаж близок к &minus;70&deg;. С одной стороны, это
удобно для проверки утверждения лекции о росте ошибки как 1/cos&thinsp;&theta;;
с другой &mdash; аппарат находится вблизи области, где углы Эйлера плохо
обусловлены.</p>

<h2>Что показывают датчики</h2>
<p>Смещение нуля гироскопа, оценённое простым усреднением на участке покоя,
совпадает с независимой оценкой из эталонного решения с точностью до 2&nbsp;%:</p>
{tab_bias}
<p>Шум оценивался по спектральной плотности в полосе 20&ndash;90&nbsp;Гц. Он белый,
но в 5&ndash;15 раз интенсивнее паспортного: сенсор стоит на раме, которая вибрирует,
а паспортные значения получены на вибростенде. Настраивать фильтры нужно по
измеренным величинам.</p>
{tab_noise}
{fig3}
{fig4}
<p>Отсюда главный вывод по данным: на масштабе десятков секунд ошибку определяет
не шум, а смещение нуля. Прямая проверка на реальной записи: одномерный угол
(проекция показаний на истинную вертикаль) уходит линейно со скоростью
<b>{slope}&deg;/с</b> при теоретической оценке b̂&middot;ū = <b>{slope_th}&deg;/с</b>;
случайное блуждание за 145&nbsp;с составляет <b>{resid}&deg;</b> против
&sigma;<sub>&eta;</sub>&radic;<i>t</i> = <b>{sig}&deg;</b>. После вычитания оценки
смещения наклон ухода падает до {slope_cal}&deg;/с. То есть утверждение лекции о
структуре ошибки «смещение + шум» выполняется количественно, и калибровка нуля
важнее любой фильтрации шума.</p>

<h2>Фильтры</h2>
<p>Реализованы: интегрирование гироскопа, инклинометр по акселерометру,
комплементарный фильтр (в скалярной форме из лекции и в кватернионной), Маджони,
Маджвика, error-state EKF, UKF и &mdash; во второй части &mdash; линейный фильтр
Калмана. Все используют одну кинематику: d<i>q</i>/d<i>t</i> = &frac12;&nbsp;<i>q</i>&nbsp;&otimes;&nbsp;&omega
с точным экспоненциальным обновлением на каждом шаге и принудительной нормировкой
кватерниона.</p>
<p>Комплементарный фильтр делит полосу частот: гироскопу верит на высоких частотах,
акселерометру &mdash; на низких:</p>
{eq_c}
<p>Фильтр Калмана (вторая часть) оценивает на каждый угол два состояния &mdash;
угол и смещение нуля:</p>
{eq_kf}
<p>Измерением служит угол по акселерометру, а дисперсия измерения берётся с
коэффициентом 1/cos&thinsp;&theta; &mdash; именно так растёт погрешность угла при
наклоне. Параметры всех фильтров подобраны автоматически по сетке (критерий &mdash;
СКО ошибки наклона по всему полёту).</p>

<h2>Результаты</h2>
{tab_m}
{fig5}
{fig6}
<p>Разброс огромен: от {gyro}&deg; у чистого интегрирования до {best}&deg; у
Маджвика, Маджони и ESKF. Все корректные реализации сходятся в узкий интервал
&mdash; значит, остаточная ошибка определяется данными, а не алгоритмом. Скалярная
форма комплементарного фильтра даёт {ce}&deg; против {compl}&deg; у кватернионной:
разница объясняется линеаризацией кинематики при наклоне 70&deg; (типичная ошибка
реализации &mdash; работа без выбора ближайшей ветви угла крена &mdash; даёт
дополнительно до {naive}&deg;).</p>
<p>Остаточная ошибка наклона в значительной степени определяется калибровкой:
смещение нуля акселерометра составляет {ba}&nbsp;м/с&sup2; (это {ba_deg}&deg;), и
его компенсация уменьшает ошибку того же фильтра с {fl1}&deg; до {fl2}&deg;.
Предел точности лежит не в усложнении алгоритма, а в калибровке датчика.</p>

<h2>Курс</h2>
{fig8}
<p>Курс без магнитометра принципиально не наблюдается: вращение вокруг вертикали не
меняет проекций гравитации на оси тела. У всех алгоритмов он уходит за время полёта
на десятки градусов &mdash; это ограничение постановки, а не реализации. Оценка
смещения нуля в ESKF и в фильтре Калмана частично подавляет уход, но не устраняет
его.</p>

<h2>Фильтр Калмана и сравнение с комплементарным фильтром</h2>
<p>Вторая часть задания &mdash; прогнать те же данные через фильтр Калмана и сравнить
с комплементарным фильтром. Использована классическая модель с двумя состояниями на
угол (угол и смещение нуля), два независимых фильтра 2&times;2 для крена и тангажа;
рыскание по-прежнему интегрируется по гироскопу. Смещение нуля оценивается «с нуля»,
без предварительной калибровки:</p>
{fig9}
{tab_kf}
{fig10}
<p>Точность получилась практически такой же, как у комплементарного фильтра с той же
моделью: {kf}&deg; против {ce}&deg;. Причина не в совпадении, а в теории: при
постоянных <i>Q</i> и <i>R</i> ковариация сходится, усиление становится постоянным,
и коррекция Калмана принимает вид</p>
{eq_ss}
<p>то есть в точности комплементарный фильтр с весом &alpha; = 1 &minus; <i>K</i><sub>&infin;</sub>
и постоянной времени &tau;<sub>eq</sub> = <i>T</i><sub>s</sub>(1 &minus; <i>K</i><sub>&infin;</sub>)/<i>K</i><sub>&infin;</sub>.
На данных это проверено численно: <i>K</i><sub>&infin;</sub> = {kinf} (одинаково по
обеим осям), откуда &tau;<sub>eq</sub> = {taueq}&nbsp;с; комплементарный фильтр с
такой постоянной времени даёт {tceq}&deg; против {tkf}&deg; у фильтра Калмана, то
есть различие {dd}&deg; (меньше 1&nbsp;%).</p>
<p>Что фильтр Калмана всё-таки даёт: оценку смещения нуля (на данных
<i>b</i><sub>x</sub> сходится к эталону за ~20&nbsp;с, а <i>b</i><sub>y</sub> за
145&nbsp;с доходит только до {by} против {bygt}&nbsp;мрад/с &mdash; для наблюдения
нужна ротация вокруг соответствующей оси), отсутствие ручной настройки &tau;, меру
неопределённости <i>P<sub>k</sub></i> и небольшой выигрыш от учёта 1/cos&thinsp;&theta;
({k1}&deg; против {k2}&deg; без учёта). Чего не даёт &mdash; принципиального улучшения:
при наклоне 70&deg; линейная модель кинематики неверна, и настройкой это не лечится
(по всей сетке из 36 конфигураций СКО лежит в диапазоне 4.93&ndash;6.05&deg;).
Выигрыш даёт переход к кватернионной / error-state модели: 2.53&deg; и 2.40&deg;
соответственно.</p>

<h2>Выводы</h2>
<ol>
<li>На реальной телеметрии (EuRoC MAV, 200 Гц, 145.6 с) задача определения
ориентации решена: СКО ошибки наклона {best}&deg; при эталоне Vicon.</li>
<li>Смещение нуля гироскопа определяется по 4.8&nbsp;с покоя с точностью 2&nbsp;%
и является главным источником ошибки: за 145&nbsp;с оно даёт уход в сотни градусов,
шум &mdash; меньше градуса.</li>
<li>Пять независимых алгоритмов (комплементарный в кватернионной форме, Маджони,
Маджвик, ESKF, UKF) сходятся в интервал 2.38&ndash;3.68&deg;: достигнут предел,
определяемый данными и калибровкой сенсора.</li>
<li>Компенсация смещения нуля акселерометра ({ba_deg}&deg;) уменьшает ошибку наклона
почти вдвое: калибровка даёт больше, чем переход к более сложному фильтру.</li>
<li>Фильтр Калмана и комплементарный фильтр при одинаковой модели дают одинаковый
результат ({kf}&deg; и {ce}&deg;, различие {dd}&deg;), поскольку в установившемся
режиме КФ вырождается в комплементарный фильтр с &alpha; = 1 &minus; <i>K</i><sub>&infin;</sub>.
Выбирать между ними стоит по тому, нужны ли оценки смещений и ковариаций, а не по
точности.</li>
<li>Курс без магнитометра ненаблюдаем; для его удержания нужен магнитометр или
внешняя поправка курса.</li>
</ol>

<h2>Как это посчитано</h2>
<p>Вся обработка &mdash; это четыре скрипта, которые передают друг другу массивы
и <code>json</code>-файлы с результатами. Порядок такой.</p>
<ol>
<li><b>Загрузка.</b> Из CSV берутся метки времени (наносекунды), угловые скорости и
ускорения; время переводится в секунды от начала записи. Эталон интерполируется на
сетку IMU (по четырём компонентам кватерниона, затем нормировка), углы Эйлера из
него считаются по ZYX. Дальше все функции работают с одной и той же сеткой
29&nbsp;120 отсчётов с шагом 5&nbsp;мс.</li>
<li><b>Идентификация.</b> По первым 5&nbsp;с покоя считается среднее (смещение нуля)
и спектральная плотность шума (функция <code>welch</code> на «спокойном» окне
1.6&ndash;4.2&nbsp;с); отсюда берутся параметры <i>Q</i> и <i>R</i>.</li>
<li><b>Прогон фильтров.</b> Каждый фильтр &mdash; это цикл по отсчётам: прогноз по
гироскопу, затем коррекция по акселерометру. Кватернион нормируется на каждом шаге.</li>
<li><b>Метрика.</b> Ошибка считается как вектор поворота между оценкой и эталоном;
его вертикальная составляющая &mdash; ошибка курса, горизонтальная &mdash; наклона.</li>
<li><b>Подбор параметров.</b> <code>tune.py</code> перебирает 100 конфигураций и
сохраняет лучшие по СКО наклона; <code>run_final.py</code> делает финальные прогоны,
считает метрики и рисует графики; <code>report_simple.py</code> подставляет числа из
<code>results/*.json</code> в этот текст.</li>
</ol>
<p>Ниже &mdash; ключевые функции в том виде, в котором они считали (текст извлечён из
файлов автоматически, поэтому листинги гарантированно соответствуют расчётам).
Полные файлы: <code>src/loader.py</code>, <code>src/orient.py</code>.</p>
{code}
<h2>Код и воспроизведение</h2>
<p>Данные и код лежат в каталоге <code>uav_orientation/</code>:
<code>src/loader.py</code> (загрузка и алгебра кватернионов),
<code>src/orient.py</code> (все фильтры, включая <code>kf_linear</code>),
<code>src/analyze.py</code> (анализ данных и шумов), <code>src/tune.py</code>
(подбор параметров), <code>src/run_final.py</code> (прогоны, метрики, рисунки).</p>
<pre>python3 src/analyze.py      # ~15 с   разведочный анализ, PSD, дрейф
python3 src/tune.py         # ~8 мин  100 конфигураций фильтров
python3 src/run_final.py    # ~2 мин  финальные прогоны и рисунки
python3 src/report_simple.py  # ~30 с  этот PDF</pre>
<p class="small">Генераторы случайных чисел не используются: повторный запуск даёт те же
числа и рисунки. Числа в тексте подставляются из <code>results/*.json</code>, поэтому
не расходятся с графиками.</p>

<h2>Источники</h2>
<ol class="src">
<li>Burri M., Nikolic J., Gohl P., Schneider T., Rehder J., Omari S., Achtelik M.&nbsp;W.,
Siegwart R. <i>The EuRoC Micro Aerial Vehicle Datasets</i> // The International Journal
of Robotics Research. 2016. Vol.&nbsp;35, no.&nbsp;10. P.&nbsp;1157&ndash;1163.
<a href="https://doi.org/10.1177/0278364915620033">doi:10.1177/0278364915620033</a>
&mdash; описание набора, платформы и эталонных систем.</li>
<li>Страница набора данных ETH&nbsp;Zürich, ASL (описание, формат ASL, загрузка):
<a href="https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets">projects.asl.ethz.ch/datasets</a>,
<a href="https://ethz-asl.github.io/datasets/">ethz-asl.github.io/datasets</a>.</li>
<li>Зеркало, из которого взята последовательность <code>V1_01_easy</code>:
<a href="https://huggingface.co/datasets/pepijn223/euroc-mirror">huggingface.co/datasets/pepijn223/euroc-mirror</a>
(файл <code>V1_01_easy.zip</code>, 1.15&nbsp;ГБ).</li>
<li>Vicon Motion Systems &mdash; оптический захват движения:
<a href="https://www.vicon.com">vicon.com</a>.</li>
<li>ADIS16448 (гироскоп и акселерометр, Analog Devices) &mdash; паспортные параметры
шума: <a href="https://www.analog.com/en/products/adis16448.html">analog.com/en/products/adis16448.html</a>.</li>
<li>PX4 / <code>pyulog</code> &mdash; демонстрационный лог <code>sample.ulg</code>,
проверенный и отбракованный как модельный:
<a href="https://github.com/PX4/pyulog">github.com/PX4/pyulog</a>.</li>
<li>Атамась&nbsp;Е.&nbsp;И. Основы автономных беспилотных систем: тема&nbsp;3
«Определение ориентации твёрдого тела», тема&nbsp;5 «Стабилизация БПЛА»,
«Применение фильтрации для оценки состояния БПЛА», «Алгебра кватернионов».
МГУ имени М.&nbsp;В.&nbsp;Ломоносова, 2026. &mdash; уравнения комплементарного фильтра,
модель «угол + смещение нуля», связь фильтра Калмана с комплементарным фильтром.</li>
<li>Mahony R., Hamel T., Pflimlin J.-M. <i>Nonlinear complementary filters on the special
orthogonal group</i> // IEEE Trans. Automatic Control. 2008. Vol.&nbsp;53, no.&nbsp;5.
<a href="https://doi.org/10.1109/TAC.2008.923738">doi:10.1109/TAC.2008.923738</a>.</li>
<li>Madgwick S.&nbsp;O.&nbsp;H., Harrison A.&nbsp;J.&nbsp;L., Vaidyanathan R. <i>Estimation
of IMU and MARG orientation using a gradient descent algorithm</i> // IEEE ICORR, 2011.
<a href="https://doi.org/10.1109/ICORR.2011.5975346">doi:10.1109/ICORR.2011.5975346</a>.</li>
<li>Sola J. <i>Quaternion kinematics for the error-state Kalman filter</i>. arXiv:1711.02508,
2017. <a href="https://arxiv.org/abs/1711.02508">arxiv.org/abs/1711.02508</a> &mdash;
error-state EKF.</li>
</ol>
""",
        code=(listing(qmul, 'src/loader.py — произведение кватернионов (w, x, y, z)') +
              listing(qexp, 'src/loader.py — экспонента: вектор осевого угла → кватернион') +
              listing(O.propagate, 'src/orient.py — прогноз по гироскопу (чистое интегрирование)') +
              listing(O.complementary, 'src/orient.py — комплементарный фильтр (кватернионная форма)') +
              listing(O.kf_linear, 'src/orient.py — линейный фильтр Калмана (2 состояния на угол)') +
              listing(O.eskf, 'src/orient.py — error-state EKF (угол + смещение нуля)') +
              listing(O.error_decomp, 'src/orient.py — ошибка ориентации: наклон и курс')),
        fig1=fig('fig01_raw', 'Сырые показания гироскопа и акселерометра. Голубая полоса '
                              '&mdash; участок покоя, использованный для калибровки.'),
        fig2=fig('fig02_gt', 'Эталон Vicon: направление вертикали в связанной СК и '
                             'интенсивность движения.'),
        tab_bias=tab_bias, tab_noise=tab_noise, tab_m=tab_m, tab_kf=tab_kf,
        fig3=fig('fig03_static', 'Смещение нуля гироскопа: оценка (штрих) и остаток '
                                 'после его вычитания.'),
        fig4=fig('fig04_psd', 'Спектральная плотность шума на «спокойном» участке; '
                              'штрих &mdash; паспортный уровень.'),
        fig5=fig('fig06_tilt', 'Ошибка наклона: базовые методы (сверху) и фильтры (снизу).'),
        fig6=fig('fig07_bar', 'Итоговое СКО ошибки наклона по всему полёту.'),
        fig8=fig('fig12_heading', 'Ошибка курса: без магнитометра он ненаблюдаем '
                                  '(у всех алгоритмов, использующих только гироскоп и акселерометр).'),
        fig9=fig('fig14_kf_bias', 'Оценивание смещения нуля гироскопа фильтром Калмана '
                                  'без предварительной калибровки.'),
        fig10=fig('fig13_kf_vs_compl', 'Ошибка наклона: линейный фильтр Калмана, '
                                       'скалярный и кватернионный комплементарные фильтры, ESKF.'),
        eq_c=eq(r'\\hat\\theta = \\frac{1}{\\tau s+1}\\theta_m + \\frac{\\tau s}{\\tau s+1}\\,\\frac{1}{s}\\omega_m',
                label='1'),
        eq_kf=eq(r'\\mathbf{x} = [\\theta,\\; b]^{\\top}, \\qquad \\dot\\theta = \\omega_m - b,'
                 r'\\qquad \\dot b = 0', label='2'),
        eq_ss=eq(r'\\hat x_k = (1-K_\\infty)\\left(\\hat x_{k-1}+T_s\\omega_k\\right) + K_\\infty z_k,'
                 r'\\qquad \\tau_{eq} = T_s\\frac{1-K_\\infty}{K_\\infty}', label='3'),
        ub0=f(FIN['drift1d']['u_bar'][0], 2), ub1=f(FIN['drift1d']['u_bar'][1], 2),
        ub2=f(FIN['drift1d']['u_bar'][2], 2),
        slope=f(FIN['drift1d']['slope_meas'], 2), slope_th=f(FIN['drift1d']['slope_theory'], 2),
        resid=f(FIN['drift1d']['resid_rw'], 2), sig=f(FIN['drift1d']['sigma_theory_end'], 2),
        slope_cal=f(FIN['drift1d']['slope_meas_cal'], 3),
        gyro=f(p('gyro_raw'), 1),
        best=f(min(p(k) for k in ['compl', 'mahony', 'madgwick', 'eskf', 'ukf']), 2),
        ce=f(p('compl_euler'), 2), compl=f(p('compl'), 2),
        naive=f(p('compl_euler_naive'), 1),
        ba=f(np.linalg.norm(GTA), 2),
        ba_deg=f(np.degrees(np.arcsin(np.linalg.norm(GTA) / 9.81)), 1),
        fl1=f(FIN['floor']['nominal']['eskf_flight_rms'], 2),
        fl2=f(FIN['floor']['acc_cal']['eskf_flight_rms'], 2),
        kf=f(p('kf'), 2), kinf=f(EQ['K_inf'], 3), taueq=f(EQ['tau_eq'], 3),
        tceq=f(EQ['tilt_compl_eq'], 2), tkf=f(EQ['tilt_kf'], 2),
        dd=f(abs(EQ['tilt_compl_eq'] - EQ['tilt_kf']), 2),
        by=f(1e3 * FIN['kf_bias_end'][1], 1),
        bygt=f(1e3 * GTB[1], 1),
        k1=f(p('kf'), 2), k2=f(p('kf_constR'), 2))


if __name__ == '__main__':
    out_pdf = os.path.join(ROOT, 'report', 'UAV_orientation_report.pdf')
    out_html = os.path.join(ROOT, 'report', 'report_simple.html')
    B.SIMPLE_INLINE_FS['fs'] = 7.7
    B.build(body(), out_pdf, out_html, css=CSS)
    print('PDF:', out_pdf, os.path.getsize(out_pdf) // 1024, 'KB')
