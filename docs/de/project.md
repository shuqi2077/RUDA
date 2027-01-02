# Ruda — Hochleistungsrechnen mit Rust

![Rust](https://img.shields.io/badge/Rust-2024_Edition-orange?logo=rust&logoColor=white)
[![License: Apache-2.0 (No-Claude)](https://img.shields.io/badge/License-Apache--2.0_(No--Claude)-blue.svg)](../../LICENSE)
![Sprache](https://img.shields.io/github/languages/top/shuqi2077/RUDA)
![Forks](https://img.shields.io/github/forks/shuqi2077/RUDA?style=flat)
![Issues](https://img.shields.io/github/issues/shuqi2077/RUDA)
![Letzter Commit](https://img.shields.io/github/last-commit/shuqi2077/RUDA?display_timestamp=committer)

[English](../../README.md) | [简体中文](../zh/project.md) | [日本語](../ja/project.md) | **Deutsch** | [Русский](../ru/project.md)

Ruda ist eine Rust-Bibliothek für Hochleistungsrechnen. Sie baut einen vollständigen Software-Stack auf, von GPU-Kernels, Compilern und Laufzeitumgebungen bis hin zu mathematischen Berechnungen, Tensoren und Modellen.

Ruda entwickelt Rust-Kompilierungs- und Ausführungspfade für PTX, HIP und eigene ISAs und behält zugleich den CUDA-C++-Kompilierungspfad bei. Kontrollierte `unsafe`-Kapselung auf niedriger Ebene verbindet sich mit Rusts Typsystem, Ownership und Borrowing auf höheren Ebenen und ermöglicht sowohl hardwarenahe Leistungskontrolle als auch Speichersicherheit auf höherer Ebene.

## Schnellstart

Für den Direct-PTX-Pfad sind lediglich Git, Rust/Cargo, eine Linker-Toolchain sowie eine NVIDIA-GPU samt Treiber erforderlich (**kein CUDA Toolkit und kein `nvcc` nötig**). Installationsdetails stehen unter [Umgebung einrichten](getting-started.md).

### Eine veröffentlichte Crate verwenden

Fügen Sie das [CUDA-Backend](https://crates.io/crates/ruda-driver-cuda) zur `Cargo.toml` Ihrer Anwendung hinzu:

```toml
[dependencies]
ruda-driver-cuda = { version = "0.4", features = ["direct-ptx"] }
```

Die folgenden Beispiele werden aus einem Quellcode-Checkout ausgeführt.

### Klonen

```sh
git clone https://github.com/shuqi2077/RUDA.git
cd RUDA
```

### Einen GPU-Kernel ausführen

Wählen Sie in Ihrer Shell den direkten PTX-Compiler:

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

Erstellen und starten Sie anschließend das Beispiel:

```sh
cargo run --release --locked -p ruda-driver-cuda --features direct-ptx --example ptx-runtime
```

Das Beispiel führt FP32-Addition auf der GPU aus und gibt `PASS`-Zeilen sowie Zähler des Kompilierungscaches aus. Wählen Sie eine von GPU und Treiber unterstützte [PTX-Version](ptx.md).

### Text mit ruLLM erzeugen

Legen Sie ein lokales Qwen3.5-0.8B-Modell unter `./models/qwen35` ab oder ersetzen Sie den folgenden Pfad durch Ihr Modellverzeichnis. Modelldateien sind nicht enthalten; siehe [Modell vorbereiten](model-inference.md#bereiten-sie-ein-lokales-modell-vor).

```sh
cargo run --release --locked -p ruda-llm --features nvidia-ptx --example qwen35_generate -- ./models/qwen35 "The capital of France is" 8 1
```

Das Beispiel gibt den erzeugten Text und die Token-IDs aus. Um stattdessen den CUDA-C++-/NVRTC-Pfad zu verwenden, setzen Sie `RUDA_CUDA_COMPILER` vor dem Start des jeweiligen Beispiels auf `nvrtc`.

### Das native PyTorch-Backend verwenden

`ruda-torch` registriert das Multi-Backend-PyTorch-Gerät `ruda:0` (sowie Multi-GPU `ruda:0..N`) für NVIDIA Direct-PTX, AMD ROCm, Apple Metal, WebGPU, CPU und Huawei Ascend CANN — inklusive bidirektionalem Zero-Copy-**DLPack** und `ruda_torch.transfer_to_ruda()` für bestehende `.cuda()`-Skripte. Für einen Quellcode-Build (CPython `3.10–3.13`) installieren Sie PyTorch und setuptools, stellen einen C++20-Compiler bereit und führen im Stammverzeichnis Folgendes aus (unter Windows in einer x64-MSVC-Entwicklershell):

```sh
cargo build --locked -p ruda-torch-native
python -m pip install --no-build-isolation --no-deps -e ./ruda-torch/python
```

Der Standardlader findet diesen Debug-Build automatisch. Für einen Release-Build oder einen anderen Speicherort setzen Sie `RUDA_TORCH_LIBRARY` auf den Bibliothekspfad. Rust-Bibliothek und C++-Erweiterung müssen beide **ABI 10** verwenden und gemeinsam neu erstellt werden.

```python
import torch
import ruda_torch

x = torch.arange(4, dtype=torch.float32).to("ruda:0")
print((x + x).cpu())
```

[v0.4.0](https://github.com/shuqi2077/RUDA/releases/tag/v0.4.0) enthält Linux- und Windows-x86_64-Wheels mit Python-Paket, C++-Erweiterung und nativer Rust-Bibliothek. Beide benötigen CPython 3.13: Linux nutzt PyTorch `2.10.0+cu126` (Build auf Ubuntu 24.04), Windows `2.13.0+cu130`. Die Python-Paketversion ist `ruda-torch==0.4.0`; siehe [Release-Installation](../../ruda-torch/README.md#release-wheels). `ruda-torch-native` wird aus dem Quellcode erstellt und ist kein crates.io-Paket.

## Aufbau des Stacks

Ein Repository, mehrere Crates mit klar abgegrenzten Zuständigkeiten. Von Fachbibliotheken bis zu übergeordneten Frameworks ist der Stack in Schichten gegliedert und wird gemeinsam entwickelt.

| Schicht | Komponenten |
| --- | --- |
| Gemeinsame Schnittstellenverträge | `ruda-core` |
| Kompilierung und Kernels | `ruda-compiler` (Direct-PTX, NVRTC, SPIR-V, MLIR, Ascend CCE), `ruda-kernel`, `ruda-triton` |
| Laufzeit und Treiber-Backends | `ruda`, `ruda-driver-cuda/hip/metal/wgpu/cpu/cann` |
| Fach- & Wissenschaftsbibliotheken | ruBLAS, ruDNN, ruPRIM, ruFFT, ruRAND, ruSPARSE, ruTENSOR, ruSOLVER, ruINTEGRATE |
| Kollektive Kommunikation | ruCCL (IPC/NVLink P2P, ibverbs RDMA, HCCL), `ruda-communication` |
| Tensoren und Frameworks | `ruda-tensor*`, `ruda-autodiff`, `ruda-fusion` |
| PyTorch-Integration | `ruda-torch-native`, `ruda-torch-ascend`, `ruda_torch` (Python `cp310–cp313`, `ruda:0..N`) |
| Modelle und Daten | `ruLLM`, `ruda-train`, `ruda-model`, `ruda-nn`, `ruda-optim`, `ruda-onnx`, `ruda-store`, `ruda-dataset` |

## Native GPU-Inferenz

- **Operatoren:** Native PyTorch-Matrixoperationen verwenden ruBLAS. Rechenpfade mit FP16/BF16-Speicherung, fusionierte LayerNorm/RMSNorm auf der letzten Achse und warp-parallele Softmax/Reduktionen verringern Zwischentensoren und separate Kernel-Aufrufe.
- **Seitenbasierte GQA und MLA:** Öffentliche ruDNN-Kernels lesen physische KV-Seiten direkt für Prefill/Decode mit variablen Längen. `ruda_torch.PagedAttentionPlan` unterstützt `splits=1..32`, das Zusammenführen von Teilergebnissen in FP32 und die Wiederverwendung des Arbeitsbereichs; Standard ist `splits=1`. Schreibzugriffe auf gemeinsam genutzte Caches behalten den Copy-on-Write-Schutz.
- **MoE:** Gruppiertes Sigmoid-Routing und segmentierte Experten-Matrixmultiplikation verwenden Experten-Offsets auf dem Gerät. Der FP16/BF16-Tensor-Core-Pfad muss ausdrücklich gewählt werden; der bestehende Experten-Einstieg verwendet standardmäßig die skalare GPU-Strategie. Routergewichte bei fester Auswahl und Expertenprojektionen bieten auch Training erster Ordnung mit FP32-Gradienten für Router- und Expertengewichte; siehe [ruDNN](libraries/rudnn.md) und [gruppierten Rückwärtslauf](libraries/rublas.md).
- **Streams und Ereignisse:** `ruda_torch.Stream`, `Event` und `record_stream` sind in die native Laufzeit integriert. Die Ausführung ist standardmäßig synchron; setzen Sie vor dem ersten nativen Aufruf `RUDA_TORCH_ASYNC=1`, um asynchrone Aufrufe zu aktivieren. Explizite Synchronisation und Rückübertragung zum Host warten weiterhin auf den Abschluss.

Seitenbasierte Attention mit Fließkomma-Caches benötigt zusammenhängende FP32/FP16/BF16-Tensoren gleichen Datentyps auf demselben Gerät und derselben Ausführungsqueue. Sie unterstützt Vorwärtslauf und Rückwärtslauf erster Ordnung, aber keine beliebigen externen Masken. PyTorch verwendet standardmäßig atomare Historiengradienten; `backward_strategy="ordered"` wählt den atomikfreien Pfad. Historienzeilen-Cache und physische Seitenkompaktierung sind opt-in. MLA/MoE sind wiederverwendbare Komponenten; vollständige Modelladapter müssen Projektionen, Positionskodierung, Routingparameter und die Verwaltung des Cache-Eigentums bereitstellen.

[Packed-Quantisierung](../en/native-pytorch-api.md#packed-quantization-and-checkpoint-import) ergänzt INT2/3/4/5/6/8, FP4/FP8 Linear/Embedding, Standard-GPTQ v1/v2, gängige GGUF-Formate, Kalibrierung und affine QAT. Quantisierte MHA/GQA/MLA-KV-Caches sind nur für Inferenz vorgesehen. Das Release enthält außerdem [A100-Tuningtabellen](../en/stack-autotuning.md#distributed-a100-tables), deren Wiederverwendung exakte Cache-Schlüssel und gültige Einträge voraussetzt.

## Wege zur Hardware

- **NVIDIA-GPUs:** CUDA C++ → NVRTC → PTX ist der standardmäßige Kompilierungspfad. Auch die direkte Erzeugung IR → PTX kann ausdrücklich gewählt werden. Beide Pfade werden über den NVIDIA-Treiber ausgeführt.
- **Weitere Ausführungs-Backends:** Backend-Quellcode für CPU, WGPU und HIP ist vorhanden. Den Unterstützungsumfang beschreibt [Kompatibilität](compatibility.md).

## Erkunden und beitragen

- [Ruda-Dokumentation](README.md): Schnellstart, Programmierleitfäden, Compiler, API-Referenzen und Handbücher der Rechenbibliotheken.
- [NVIDIA-Demo](getting-started.md): Das Beispiel und seine Voraussetzungen kennenlernen.
- [Beitragsleitfaden](CONTRIBUTING.md): Zu Operatoren, Compilern, Laufzeitumgebungen und Frameworks beitragen.

Wenn Sie sich für Rust, GPU-Kernels, Compiler oder Hochleistungsrechnen interessieren, helfen Sie mit, diesen Stack weiterzuentwickeln und schneller zu machen.

## Herkunft und Lizenzierung

[Hinweise zu Drittanbietern](../../THIRD_PARTY_NOTICES.md)

Originärer Ruda-Softwarecode, für den das Projekt das Recht zur Lizenzvergabe besitzt, steht unter der [Apache 2.0 + NO CLAUDE License (ApacheNC-2.0)](../../LICENSE). Dateien Dritter behalten ihre ursprünglichen Lizenzen; die Lizenz im Stammverzeichnis setzt die `MIT OR Apache-2.0`-Deklarationen übernommener Komponenten nicht außer Kraft.
