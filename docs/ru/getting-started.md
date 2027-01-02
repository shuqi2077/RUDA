# Установка и быстрый запуск

[English](../en/getting-started.md) | [简体中文](../zh/getting-started.md) | [日本語](../ja/getting-started.md) | [Deutsch](../de/getting-started.md) | **Русский**

[Документация](README.md) · [Далее: Руководство по программированию](programming-guide.md) · [中文](../zh/getting-started.md)

## 1. Выберите точку входа.

|Задача|Точка входа|
| --- | --- |
|Запись ядер GPU|`ruda-kernel::dsl` и среда выполнения устройства|
|Используйте матричное умножение, БПФ или сокращение.|[Вычислительные библиотеки](libraries/README.md)|
|Работа с тензорами и фреймворками|[Тензоры и фреймворки](tensor-framework.md)|
|Обучение моделей и сохранение состояния|[Обучающее руководство](training.md)|
|Загрузка моделей и создание текста или изображений обработки|[Руководство по выводу модели](model-inference.md)|
|Интеграция бэкенда устройства|[Драйвер API](driver-api.md)|

Используйте Ruda из исходной рабочей области.

## 2. Подготовьте среду NVIDIA.

Для пути Direct-PTX (`RUDA_CUDA_COMPILER=ptx`) требуются только Rust/Cargo, компоновщик вашей платформы и драйвер NVIDIA GPU (**установка CUDA Toolkit и `nvcc` не требуется**). CUDA Toolkit (NVRTC) нужен только при явном выборе `RUDA_CUDA_COMPILER=nvrtc`.

Проверьте окружение:

```powershell
rustc --version --verbose
cargo --version
nvidia-smi
```

Установите `CUDA_PATH`, чтобы выбрать корень CUDA Toolkit. В Windows укажите каталог установленной версии, а не родительский каталог, содержащий несколько версий. См. [интерфейс пути установки CUDA](../../ruda-driver/cuda/src/lib.rs).

## 3. Постройте пример

Когда среда сборки готова, запустите:

```powershell
cargo build --locked -p ruda-driver-cuda --features direct-ptx --example ptx-runtime
```

Для примера `ptx-runtime` требуется `direct-ptx`. Включение этой функции само по себе не меняет компилятор по умолчанию.

## 4. Выберите путь компиляции и запустите.

Выберите один путь в отдельном сеансе PowerShell. Прежде чем продолжить, устраните любую ошибку команды.

Путь CUDA C++/NVRTC по умолчанию:

```powershell
$env:RUDA_CUDA_COMPILER = 'nvrtc'
cargo run --locked -p ruda-driver-cuda --features direct-ptx --example ptx-runtime
```

Прямой путь PTX:

```powershell
$env:RUDA_CUDA_COMPILER = 'ptx'
$env:RUDA_PTX_VERSION = '8.0'
cargo run --locked -p ruda-driver-cuda --features direct-ptx --example ptx-runtime
```

Версия PTX должна соответствовать вашему целевому GPU и драйверу. См. [Справочник по внутренней части PTX](ptx.md).

В примере выполняется сложение FP32 различной длины, проверяются результаты и хвостовые контрольные значения при повторных выполнениях, а также выводятся счетчики кэша. См. [Примеры и руководства](samples.md) для дополнительных случаев.

## 5. Продолжать разработку

Выполните выбор устройства, загрузку данных и запуск ядра в примере, затем прочитайте [руководство по программированию](programming-guide.md). В случае ошибок сборки, загрузки драйвера или выполнения используйте [Отладка и диагностика](debugging.md), чтобы определить место сбоя.
