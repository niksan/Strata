[![niksan / Strata — Muse Glimmer 1.5 30B на одной RTX 3090](docs/media/muse-3090.svg)](https://github.com/niksan/Strata/tree/muse-glimmer15-1m)

# Strata для Muse Glimmer 1.5 30B

**[Открыть ветку Muse и полное руководство →](https://github.com/niksan/Strata/tree/muse-glimmer15-1m)**

В этом форке можно запустить Muse в исходном INT4 с DFlash‑2 на одной RTX 3090. Доступны обычное окно 64K и экспериментальные 512K и 1M. Ширина префилла — 256 токенов для всех трёх профилей.

## Установка на Linux

Для сборки нужны CUDA Toolkit 13 с `nvcc`, подходящий драйвер NVIDIA, CMake 3.20+, C++20 с OpenMP, заголовки OpenSSL и Python 3.10+ с `venv`. Скрипт находится в ветке `muse-glimmer15-1m`. Скопируйте команду целиком, включая `--branch`.

```bash
git clone --single-branch --branch muse-glimmer15-1m https://github.com/niksan/Strata.git Strata-Muse
cd Strata-Muse
./muse.sh setup
./muse.sh download
./muse.sh serve 64k
```

Сборка и Python-окружение остаются в каталоге проекта. Загрузка весов занимает около 17,8 ГБ. Если у вас уже есть [этот комплект](https://huggingface.co/alesha-pro/Muse-Glimmer-1.5-30B-Uncensored-Strata/tree/1e3cad120af5eb8b54b021ffd9ad09233bb64f55), вместо загрузки укажите `export MODEL_DIR=/путь/к/модели`.

Сервер доступен на `http://127.0.0.1:18000/v1`. Имя модели — `muse-glimmer`. При температуре 0 используется DFlash‑2. Для смены режима остановите сервер через Ctrl+C и выполните одну из команд.

| Команда | Когда использовать |
|---|---|
| `./muse.sh serve 64k` | Диалог и работа с кодом. Движок повторно использует общий префикс предыдущего запроса. |
| `./muse.sh serve 512k` | Разбор большого документа за один запрос. |
| `./muse.sh serve 1m --host-embed` | Самое длинное окно с переносом таблицы входных эмбеддингов в RAM. |

![Видеопамять для глобального KV-кэша и опциональный перенос эмбеддингов в RAM](docs/media/muse-memory.svg)

На 512K и 1M каждое сообщение запускает полный префилл истории. Окно 1M вмещает 1 032 176 входных токенов при резерве 16 384 на ответ и ещё 16 для спекулятивного декодирования. Заполнение окна может занять больше часа. [Как проверить поиск ключа, префилл и генерацию](https://github.com/niksan/Strata/tree/muse-glimmer15-1m#как-проверить-контекст).

## Ветки и авторы

- [`muse-glimmer15-1m`](https://github.com/niksan/Strata/tree/muse-glimmer15-1m) содержит движок Muse, скрипт установки и тест контекста.
- В `main` сохранён исходный код для Qwen. [Руководство и замеры Алексея](QWEN.md) относятся к его сборкам. Результаты прямого сравнения с Muse здесь не приводятся.
- Форк основан на [alesha-pro/Strata](https://github.com/alesha-pro/Strata/tree/muse-glimmer15-sm86) и [Niko1221/Strata](https://github.com/Niko1221/Strata). Модель и DFlash‑2 выпустила [Meta](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4).
