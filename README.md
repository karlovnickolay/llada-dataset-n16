# Сбор датасета LLaDA для 16 токенов

Скрипт собирает все 65 535 нетерминальных состояний для каждого фиксированного ответа. Формат совпадает с прежними шардами Kaggle: бит `i` маски состояния означает раскрытую позицию `i`, а `logq + logsel` даёт логарифм вероятности раскрыть эту позицию с токеном из ответа.

## Установка на сервере

Нужны Linux, Python 3.11, одна A100 80 ГБ с драйвером NVIDIA и доступ к Hugging Face для первой загрузки. Выделите около 20 ГБ под кэш модели отдельно от места под результаты.

```bash
git clone https://github.com/karlovnickolay/llada-dataset-n16.git
cd llada-dataset-n16
nvidia-smi
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

Для клонирования нужен доступ к приватному репозиторию. Модель [LLaDA-8B-Base](https://huggingface.co/GSAI-ML/LLaDA-8B-Base) и [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext/tree/main/wikitext-103-raw-v1) скачиваются автоматически с фиксированных ревизий. Сбор идёт в BF16 на GPU, статистики переходов считаются в FP64.

## Запуск

```bash
# Быстрая проверка окружения на 8 токенах
python collect.py --n 8 --prompts 1 --out results/smoke

# Пример основного сбора на 16 токенах, 100 промптов
python -u collect.py --split heldout --seed 1 --prompts 100 --out results/llada_n16_T1.0
```

На каждый промпт сохраняется одно продолжение из корпуса и два ответа сэмплера. По умолчанию в шарде один промпт. Для продолжения после остановки повторите команду. Готовые шарды будут пропущены, прерванный шард посчитается заново. Скрипт печатает скорость в состояниях в секунду и время до конца текущего шарда. При нехватке VRAM добавьте `--batch-size 16`.

## Результат

Передайте каталог с `meta.json`, `status.json` и `shard_*.npz`. Шарды содержат `prompt_ids`, `prompt_global`, `prompt_local`, `response_ids`, `n`, `source`, `sampler_order`, `exact_logq`, `logq`, `logsel`, `top1`, `top2`, `entropy` и `logF`. При температуре, отличной от 1, сохраняется также `logp`. У раскрытых позиций записан `NaN`, невозможные переходы имеют `logsel = -inf`. Полностью раскрытое состояние не имеет исходящих переходов, его итоговая масса хранится в `exact_logq`.

При настройках по умолчанию один промпт требует 196 605 строк модели и около 252 МиБ массивов до сжатия. `--no-store-pair` убирает попарный `logF` и оставляет около 60 МиБ на промпт. `logq`, `logsel` и `exact_logq` сохраняются в обоих режимах.
