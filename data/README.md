# Данные

В репозитории **нет** самих CSV — они не распространяются вместе с кодом
(см. лицензию ниже). Всё восстанавливается одной командой:

```bash
python3 src/fetch_data.py
```

Скрипт читает оглавление архива `V1_01_easy.zip` (1.15 ГБ) по HTTP-диапазонам и
вытаскивает из него только нужные два файла (~9 МБ), после чего проверяет
SHA-256.

## Что должно появиться в этой папке

| Файл | Размер | SHA-256 |
|---|---|---|
| `imu0_data.csv` | 4 113 500 Б | `4cef78a5cf7c8ee5…` |
| `state_groundtruth_estimate0_data.csv` | 4 881 721 Б | `701200e6924ba845…` |

Формат — ASL (ETH Zürich):

* `imu0_data.csv`: `timestamp [ns]`, `w_RS_S_{x,y,z} [rad/s]`, `a_RS_S_{x,y,z} [m/s^2]`;
* `state_groundtruth_estimate0_data.csv`: `timestamp [ns]`, `p_RS_R` (3), `q_RS` (w, x, y, z),
  `v_RS_R` (3), `b_w_RS_S` (3), `b_a_RS_S` (3).

## Происхождение

* Набор: **EuRoC MAV**, последовательность `V1_01_easy` (лаборатория с системой
  Vicon, полёт гексакоптера AscTec Firefly, IMU ADIS16448, 200 Гц).
* Оригинал: <https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets>,
  <https://ethz-asl.github.io/datasets/>
* Использованное зеркало: <https://huggingface.co/datasets/pepijn223/euroc-mirror>
* Публикация: Burri M. et al. *The EuRoC Micro Aerial Vehicle Datasets* // IJRR.
  2016. Vol. 35, no. 10. P. 1157–1163. <https://doi.org/10.1177/0278364915620033>

## Лицензия

Данные принадлежат авторам набора (ETH Zürich, ASL) и предоставлены для
исследовательских и учебных целей; при использовании нужна ссылка на публикацию
выше. Поэтому они и не положены в репозиторий — скачиваются скриптом напрямую
из источника.

Дополнительно в наборе есть серии `MH_*` (машинный зал, эталон — лазерный трекер
Leica); в этой работе они не использовались.
