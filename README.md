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

## Modes and performance

| Mode | Scheduling | Time | Peak MLX allocations |
| --- | --- | ---: | ---: |
| Эко / Eco | Small batches, lower CPU priority, longer pauses | 46.9 s | 1.80 GB |
| Баланс / Balanced | Medium batches with short pauses | 27.8 s | 1.80 GB |
| Максимум / Maximum | Larger batches, no intentional pauses | 27.1 s | 2.08 GB |

One local run per mode on an Apple M5 with 16 GB of unified memory, using DeFormer-S and the same four-second synthetic clip. All 12 tracks matched across modes in this test. Peak MLX allocations exclude other process and system memory. These numbers do not predict full-song processing time. Eco reduces sustained activity through pauses and does not impose a hard power or memory limit.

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
