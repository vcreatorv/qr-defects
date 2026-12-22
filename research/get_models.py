"""Загружает веса QRDet и файлы моделей WeChatCV, проверяет соответствие версии пилота."""
from pathlib import Path
from hashlib import sha256
from urllib.request import urlopen

root = Path(__file__).resolve().parent
url = 'https://raw.githubusercontent.com/WeChatCV/opencv_3rdparty/wechat_qrcode/'
files = {
    'qrdet-n.pt': 'ebf5af3f16b4b474450dadf946bc700be4a2a4f650e937597b1b0bc993772e3b',
    'detect.prototxt': 'e8acfc395caf443a47f15686a9b9207b36cb8f7e6ceb8fbaf6466665e68a9466',
    'detect.caffemodel': 'cc49b8c9babaf45f3037610fe499df38c8819ebda29e90ca9f2e33270f6ef809',
    'sr.prototxt': '8ae41acba97e8b4a8e741ee350481e49b8e01d787193f470a4c95ee1c02d5b61',
    'sr.caffemodel': 'e5d36889d8e6ef2f1c1f515f807cec03979320ac81792cd8fb927c31fd658ae3',
}
for name, checksum in files.items():
    path = root / name
    if path.is_file():
        data = path.read_bytes()
    else:
        with urlopen(('https://github.com/Eric-Canas/qrdet/releases/download/v2.0_release/' if name.endswith('.pt') else url) + name, timeout=45) as response:
            data = response.read()
    if sha256(data).hexdigest() != checksum:
        raise ValueError(f"Файл {name} отличается от версии пилота")
    if not path.exists():
        path.write_bytes(data)
    print(name, 'OK')
