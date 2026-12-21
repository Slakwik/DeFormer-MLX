# DeFormer MLX

A native macOS app for separating music into 12 instrument tracks on Apple Silicon. The SwiftUI interface is in Russian. Inference runs locally with Apple MLX using the [DeFormer](https://github.com/facebookresearch/DeFormer) S and M checkpoints from Meta. This is an independent port.

**macOS 27+ · Apple Silicon · Offline inference · Noncommercial use**

[Releases](https://github.com/Slakwik/DeFormer-MLX/releases) · [Build from source](#build-from-source) · [Model weights](https://huggingface.co/facebook/DeFormer)

## Как пользоваться

1. Распакуйте приложение из релиза и откройте DeFormer MLX. Сборка подписана локально без нотариального заверения Apple. Если macOS блокирует запуск, можно собрать приложение из исходников.
2. Перетащите аудиофайл в окно. Для первого запуска попробуйте модель S, режим «Баланс» и перекрытие 25 %.
3. Выберите нужные дорожки и папку. Нажмите «Разделить». В процессе доступны пауза, отмена и оценка оставшегося времени после первого фрагмента.
4. Прослушайте дорожки или откройте новую папку в Finder. Формат экспорта — стерео WAV, 44,1 кГц, 32-bit float.

Для длинных треков перекрытие 25 % сокращает число обрабатываемых фрагментов примерно на треть по сравнению с исходными 50 %. При заметных стыках попробуйте 50 %. Модель M требует больше времени и памяти. Полный набор из 12 WAV занимает около 254 МБ на минуту музыки.

## Version 2.1

The MLX backend uses a custom paired rotary Metal kernel with explicit FP16 rounding, compiled GELU and a bounded queue of GPU operations. Checkpoints, neural precision, spectral transforms and overlap-add remain unchanged.

| Mode | Scheduling |
| --- | --- |
| Эко / Eco | One batch at a time, reduced CPU priority and longer pauses |
| Баланс / Balanced | Bounded queue with short pauses |
| Максимум / Maximum | No intentional pauses |

Eco reduces sustained activity through pauses and does not impose a hard power or memory limit. The fastest mode depends on the hardware and workload.

### Local comparison

Apple M5, 16 GB unified memory, macOS 27.0.1. Same seven-second stereo excerpt, DeFormer-S, Balanced, 25% overlap, all 12 WAV files. Each run processed two four-second windows including their shared boundary. Times include process startup, decoding and export.

| Version | Wall time | Peak MLX allocations |
| --- | ---: | ---: |
| 2.0 | 40.89 s | 1.80 GB |
| 2.1 | 30.88 s | 1.87 GB |

All 7,408,800 decoded float samples matched exactly in this comparison. Single-run results are specific to the tested input and device. Peak MLX allocations exclude the allocator cache, other process memory and the system. The audio is not part of this repository.

### Profile a local build

Use the same input and settings for both builds. This example compares the first four seconds of a 44.1 kHz stereo WAV. The benchmark reports encoder, separation and decoder wall times, excluding model loading and file I/O. It exits with an error on any sample mismatch.

```bash
PY="dist/DeFormer MLX.app/Contents/Resources/runtime/bin/python3.12"
"$PY" -IB benchmark.py "/path/to/2.0/DeFormer MLX.app" song.wav --save ref.npy
"$PY" -IB benchmark.py "dist/DeFormer MLX.app" song.wav --compare ref.npy
```

## Build from source

Use a fresh checkout on Apple Silicon running macOS 27 or later. Install Xcode Command Line Tools and [uv](https://docs.astral.sh/uv/). Allow several GB of temporary space for the Python runtime, model conversion and app bundle.

```bash
git clone https://github.com/Slakwik/DeFormer-MLX.git
cd DeFormer-MLX
./setup.sh
./build.sh
open "dist/DeFormer MLX.app"
```

Setup downloads the two pinned official checkpoints, verifies their SHA-256 digests and converts them to channels-last safetensors. PyTorch is only needed during conversion. The application bundles Python 3.12, MLX and both converted models. The core uses FP16 neural layers, NumPy spectral transforms, selective decoding and weighted overlap-add. Results can differ from FP32 PyTorch, particularly on quiet stems.

Run `./test.sh` after building. It generates a four-second stereo signal and checks all 36 outputs for length, sample rate, finite samples and signal. It reports differences between modes. Use a fresh directory for repeat tests or move the existing `run-*` directories aside.

## Credits and license

[DeFormer](https://github.com/facebookresearch/DeFormer) and [model weights](https://huggingface.co/facebook/DeFormer) © Meta Platforms, Inc. and affiliates. This adaptation is distributed under [CC BY-NC 4.0](LICENSE). See [adaptation notes](core/NOTICE.txt). Third-party dependencies retain their own licenses. This project is unaffiliated with Meta or Apple.
