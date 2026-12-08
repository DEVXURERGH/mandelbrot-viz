"""Запуск без установки пакета: py -3.12 main.py [параметры].

Скрипт добавляет src/ в sys.path и передаёт управление mathviz.cli.
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from mathviz.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
