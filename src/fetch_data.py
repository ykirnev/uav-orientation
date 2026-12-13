"""
Загрузка реальной телеметрии EuRoC MAV (V1_01_easy).

Архив последовательности весит 1.15 ГБ, но для работы нужны только два CSV
общим объёмом 9 МБ. Поэтому архив не скачивается целиком: центральная директория
ZIP и нужные записи читаются по HTTP-диапазонам (см. remote_zip.py).

Запуск:  python3 src/fetch_data.py
"""
import hashlib
import os
import sys

from remote_zip import open_remote_zip

URL = "https://huggingface.co/datasets/pepijn223/euroc-mirror/resolve/main/V1_01_easy.zip"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')

FILES = {
    'mav0/imu0/data.csv': ('imu0_data.csv',
                           '4cef78a5cf7c8ee52016a160de4b50184da2a216d615feb7ebbbb3bc99efa89e'),
    'mav0/state_groundtruth_estimate0/data.csv': (
        'state_groundtruth_estimate0_data.csv',
        '701200e6924ba845ccdeea884bd717c82d1ed91f480913ea6e2e6ccb9c0fbf6d'),
    # калибровка и паспортные параметры шума (используются в отчёте)
    'mav0/imu0/sensor.yaml': ('imu0_sensor.yaml',
        '91e6c408416f549f87e7405830b83849cca10521f3d3fc8bb3de862c2bc882d0'),
    'mav0/state_groundtruth_estimate0/sensor.yaml': (
        'state_groundtruth_estimate0_sensor.yaml',
        '7cfa7e00a38c5c4f3331ec6c388af8718db75e21cc01aa39d978ec9f8645dff5'),
    'mav0/body.yaml': ('mav0_body.yaml',
        '793286c8e95e05db8fae0cf32203b3ccb0880c646919aa59f9f9526a3b0caa28'),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    os.makedirs(DATA, exist_ok=True)
    todo = {}
    for name, (out, digest) in FILES.items():
        path = os.path.join(DATA, out)
        if os.path.exists(path) and sha256(path) == digest:
            print('уже есть:', out)
            continue
        todo[name] = (path, digest)
    if not todo:
        print('все файлы на месте, контрольные суммы совпадают')
        return 0

    print('читаю оглавление архива (1.15 ГБ не скачивается целиком)...')
    zf = open_remote_zip(URL)
    for name, (path, digest) in todo.items():
        print('  загружаю', name, '->', os.path.basename(path))
        data = zf.read(name)
        with open(path, 'wb') as f:
            f.write(data)
        got = sha256(path)
        if got != digest:
            print('ОШИБКА контрольной суммы:', got, '!=', digest)
            return 1
        print('  ok, %.1f МБ, sha256 %s…' % (len(data) / 1e6, got[:16]))

    print('\nГотово. Данные предоставлены авторами EuRoC MAV для исследований:')
    print('  Burri et al., IJRR 2016, doi:10.1177/0278364915620033')
    print('  https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets')
    return 0


if __name__ == '__main__':
    sys.exit(main())
