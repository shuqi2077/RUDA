# Ruda — высокопроизводительные вычисления на Rust

![Rust](https://img.shields.io/badge/Rust-2024_Edition-orange?logo=rust&logoColor=white)
[![License: Apache-2.0 (No-Claude)](https://img.shields.io/badge/License-Apache--2.0_(No--Claude)-blue.svg)](../../LICENSE)
![Язык](https://img.shields.io/github/languages/top/shuqi2077/RUDA)
![Форки](https://img.shields.io/github/forks/shuqi2077/RUDA?style=flat)
![Задачи](https://img.shields.io/github/issues/shuqi2077/RUDA)
![Последний коммит](https://img.shields.io/github/last-commit/shuqi2077/RUDA?display_timestamp=committer)

[English](../../README.md) | [简体中文](../zh/project.md) | [日本語](../ja/project.md) | [Deutsch](../de/project.md) | **Русский**

Ruda — библиотека высокопроизводительных вычислений на Rust, создающая полный программный стек: от GPU-ядер, компиляторов и сред выполнения до математических вычислений, тензоров и моделей.

Ruda разрабатывает пути компиляции и выполнения Rust для PTX, HIP и собственных ISA, сохраняя путь компиляции CUDA C++. Контролируемая инкапсуляция `unsafe` на нижнем уровне в сочетании с системой типов, владением и заимствованием Rust на верхних уровнях обеспечивает баланс между низкоуровневым управлением производительностью и безопасностью памяти на верхних уровнях.

## Быстрый старт

Для пути Direct-PTX необходимы только Git, Rust/Cargo, компоновщик и GPU NVIDIA с драйвером (**CUDA Toolkit и `nvcc` не требуются**). Подробности установки см. в разделе [настройки окружения](getting-started.md).

### Использование опубликованного крейта

Добавьте [бэкенд CUDA](https://crates.io/crates/ruda-driver-cuda) в `Cargo.toml` приложения:

```toml
[dependencies]
ruda-driver-cuda = { version = "0.4", features = ["direct-ptx"] }
```

Следующие примеры запускаются из каталога исходного кода.

### Клонирование

```sh
git clone https://github.com/shuqi2077/RUDA.git
cd RUDA
```

### Запуск GPU-ядра

Выберите в оболочке компилятор прямой генерации PTX:

```sh
# Bash
export RUDA_CUDA_COMPILER=ptx
export RUDA_PTX_VERSION=8.0
```

```powershell
# PowerShell
$env:RUDA_CUDA_COMPILER = 'ptx'
$env:RUDA_PTX_VERSION = '8.0'
```

Затем соберите и запустите пример:

```sh
cargo run --release --locked -p ruda-driver-cuda --features direct-ptx --example ptx-runtime
```

Пример выполняет сложение FP32 на GPU и выводит строки `PASS` и счётчики кеша компиляции. Выберите [версию PTX](ptx.md), поддерживаемую вашим GPU и драйвером.

### Генерация текста с ruLLM

Поместите локальную модель Qwen3.5-0.8B в `./models/qwen35` или замените путь ниже каталогом своей модели. Файлы модели не входят в комплект; см. [подготовку модели](model-inference.md#подготовьте-локальную-модель).

```sh
cargo run --release --locked -p ruda-llm --features nvidia-ptx --example qwen35_generate -- ./models/qwen35 "The capital of France is" 8 1
```

Пример выводит сгенерированный текст и идентификаторы токенов. Чтобы вместо этого использовать путь CUDA C++ / NVRTC, перед запуском любого из примеров задайте `RUDA_CUDA_COMPILER` значение `nvrtc`.

### Использование нативного бэкенда PyTorch

`ruda-torch` регистрирует мультибэкенд-устройство PyTorch `ruda:0` (и Multi-GPU `ruda:0..N`) для NVIDIA Direct-PTX, AMD ROCm, Apple Metal, WebGPU, CPU и Huawei Ascend CANN — с двунаправленным Zero-Copy **DLPack** и перенаправлением `.cuda()` через `ruda_torch.transfer_to_ruda()`. Для сборки из исходного кода (CPython `3.10–3.13`) установите PyTorch и setuptools, подготовьте компилятор C++20 и выполните команды ниже из корня репозитория (в Windows — в оболочке x64 MSVC):

```sh
cargo build --locked -p ruda-torch-native
python -m pip install --no-build-isolation --no-deps -e ./ruda-torch/python
```

Загрузчик по умолчанию автоматически находит эту debug-сборку. Для release-сборки или другого расположения библиотеки укажите её путь в `RUDA_TORCH_LIBRARY`. Библиотека Rust и расширение C++ должны использовать **ABI 10**; пересобирайте их вместе.

```python
import torch
import ruda_torch

x = torch.arange(4, dtype=torch.float32).to("ruda:0")
print((x + x).cpu())
```

[v0.4.0](https://github.com/shuqi2077/RUDA/releases/tag/v0.4.0) содержит Linux/Windows x86_64 wheels с пакетом Python, расширением C++ и нативной библиотекой Rust. Для обоих нужен CPython 3.13: Linux использует PyTorch `2.10.0+cu126` (сборка на Ubuntu 24.04), Windows — `2.13.0+cu130`. Версия Python-пакета — `ruda-torch==0.4.0`; см. [установку релиза](../../ruda-torch/README.md#release-wheels). `ruda-torch-native` собирается из исходного кода и не является пакетом crates.io.

## Организация стека

Один репозиторий, несколько крейтов с чётко разделёнными обязанностями. Стек организован по уровням — от предметных библиотек до высокоуровневых фреймворков — и развивается совместно.

| Уровень | Компоненты |
| --- | --- |
| Общие контракты | `ruda-core` |
| Компиляция и ядра | `ruda-compiler` (Direct-PTX, NVRTC, SPIR-V, MLIR, Ascend CCE), `ruda-kernel`, `ruda-triton` |
| Среда выполнения и драйверные бэкенды | `ruda`, `ruda-driver-cuda/hip/metal/wgpu/cpu/cann` |
| Предметные и научные библиотеки | ruBLAS, ruDNN, ruPRIM, ruFFT, ruRAND, ruSPARSE, ruTENSOR, ruSOLVER, ruINTEGRATE |
| Коллективные коммуникации | ruCCL (IPC/NVLink P2P, ibverbs RDMA, HCCL), `ruda-communication` |
| Тензоры и фреймворки | `ruda-tensor*`, `ruda-autodiff`, `ruda-fusion` |
| Интеграция с PyTorch | `ruda-torch-native`, `ruda-torch-ascend`, `ruda_torch` (Python `cp310–cp313`, `ruda:0..N`) |
| Модели и данные | `ruLLM`, `ruda-train`, `ruda-model`, `ruda-nn`, `ruda-optim`, `ruda-onnx`, `ruda-store`, `ruda-dataset` |

## Нативный GPU-инференс

- **Операторы:** Нативные матричные операции PyTorch используют ruBLAS. Вычисления с сохранением хранения FP16/BF16, объединённые LayerNorm/RMSNorm по последней оси и параллельные по варпу Softmax/редукции уменьшают число промежуточных тензоров и отдельных запусков ядер.
- **Страничные GQA и MLA:** Общедоступные ядра ruDNN напрямую читают физические страницы KV для prefill/decode переменной длины. `ruda_torch.PagedAttentionPlan` поддерживает `splits=1..32`, объединение частичных результатов в FP32 и повторное использование рабочей памяти; по умолчанию `splits=1`. Запись в общие кеши сохраняет защиту копированием при записи.
- **MoE:** Групповая sigmoid-маршрутизация и сегментированное умножение матриц экспертов используют смещения экспертов на устройстве. Путь FP16/BF16 Tensor Core выбирается явно; существующая точка входа экспертов по умолчанию использует скалярную GPU-стратегию. Веса роутера при фиксированном выборе и проекции экспертов также поддерживают обучение первого порядка; градиенты весов роутера и экспертов — FP32. См. [ruDNN](libraries/rudnn.md) и [групповой обратный проход](libraries/rublas.md).
- **Потоки и события:** `ruda_torch.Stream`, `Event` и `record_stream` интегрированы с нативной средой выполнения. По умолчанию вызовы синхронны; для асинхронной отправки задайте `RUDA_TORCH_ASYNC=1` до первого нативного вызова. Явная синхронизация и чтение данных на хост по-прежнему ожидают завершения.

Страничный Attention с кешами с плавающей точкой требует непрерывных тензоров FP32/FP16/BF16 одного типа на одном устройстве и в одной очереди выполнения. Поддерживаются прямой и обратный проход первого порядка, но не произвольные внешние маски. PyTorch по умолчанию использует атомарные градиенты истории; `backward_strategy="ordered"` выбирает путь без атомиков. Кэш строк истории и уплотнение физических страниц включаются явно. MLA/MoE — повторно используемые компоненты; полные адаптеры моделей должны предоставлять проекции, позиционное кодирование, параметры маршрутизации и управление владением кешем.

[Packed-квантизация](../en/native-pytorch-api.md#packed-quantization-and-checkpoint-import) добавляет INT2/3/4/5/6/8, FP4/FP8 Linear/Embedding, стандартный GPTQ v1/v2, распространённые GGUF, калибровку и affine QAT. Квантованные MHA/GQA/MLA KV-кеши предназначены только для инференса. [Таблицы A100](../en/stack-autotuning.md#distributed-a100-tables) из релиза требуют точного совпадения ключей кеша и неистёкшего срока действия.

## Пути к оборудованию

- **GPU NVIDIA:** Путь компиляции по умолчанию — CUDA C++ → NVRTC → PTX. Прямую генерацию IR → PTX также можно выбрать явно. Оба пути выполняются через драйвер NVIDIA.
- **Другие бэкенды выполнения:** Доступен исходный код бэкендов CPU, WGPU и HIP. Область поддержки описана в разделе [совместимости](compatibility.md).

## Изучение и участие

- [Документация Ruda](README.md): быстрый старт, руководства по программированию, компиляторы, справочники API и руководства по вычислительным библиотекам.
- [Демонстрация NVIDIA](getting-started.md): знакомство с примером и его требованиями.
- [Руководство для участников](CONTRIBUTING.md): участие в разработке операторов, компиляторов, сред выполнения и фреймворков.

Если вам интересны Rust, GPU-ядра, компиляторы или высокопроизводительные вычисления, присоединяйтесь к развитию и ускорению этого стека.

## Происхождение и лицензирование

[Уведомления о сторонних компонентах](../../THIRD_PARTY_NOTICES.md)

Оригинальный программный код Ruda, который проект вправе лицензировать, доступен по лицензии [Apache 2.0 + NO CLAUDE License (ApacheNC-2.0)](../../LICENSE). Сторонние файлы сохраняют исходные лицензии; корневая лицензия не отменяет декларации `MIT OR Apache-2.0` в перенесённых компонентах.
