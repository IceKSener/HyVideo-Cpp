# HyVideo-Cpp

HyVideo-Cpp 是一个基于 FFmpeg 和 ncnn 的视频处理命令行工具，支持视频转码、RIFE 补帧、Real-CUGAN / Real-ESRGAN 超分辨率，以及生成供 RIFE 自动判断静帧和场景切换使用的帧间评分文件。

## 功能

- **RIFE 补帧**：按配置指定目标帧率和模型，可选择 GPU、TTA 等选项。
- **超分辨率**：支持 Real-CUGAN（含降噪参数）和 Real-ESRGAN。
- **转码与压缩**：通过输出配置选择编码器、容器、像素格式和 CRF；也可限制输出分辨率。音频流会复制到输出文件。
- **帧间评分**：计算 MSE、SSIM 或分块直方图（BHis）评分，并将结果写入 `<输入文件>.scob`。RIFE 自动过滤使用 MSE 或 SSIM 评分文件；在 RIFE 配置中启用 `process` 后，可跳过静帧补帧、处理场景切换。
- **批量处理**：一次运行可指定多个任务；每个任务后面的输入路径属于该任务。

## 依赖

### 构建依赖

- CMake 3.21 或更高版本
- 支持 C++17 的 C++ 编译器（Windows 使用 MSVC）
- **ncnn**，且其 CMake package 可被 `find_package(ncnn REQUIRED)` 找到
- **FFmpeg 开发库**：`libavcodec`、`libavformat`、`libavutil`、`libswscale`
- Linux/macOS 等非 MSVC 构建还需要 `pkg-config`
- OpenMP 编译支持（代码使用 OpenMP 并行循环）
- GPU 推理需要支持 Vulkan 的 ncnn 构建和可用的 Vulkan 驱动；使用 CPU 推理时在配置中设 `"use_gpu": false`

项目已包含 `nlohmann/json` 头文件，不需要另外安装该库。

### 模型文件

三个模型的原始项目及 ncnn-Vulkan 实现：

| 模型 | 原始项目 | ncnn-Vulkan 实现 |
| --- | --- | --- |
| RIFE | [hzwer/ECCV2022-RIFE](https://github.com/hzwer/ECCV2022-RIFE) | [nihui/rife-ncnn-vulkan](https://github.com/nihui/rife-ncnn-vulkan) |
| Real-CUGAN | [bilibili/ailab — Real-CUGAN](https://github.com/bilibili/ailab/tree/main/Real-CUGAN) | [nihui/realcugan-ncnn-vulkan](https://github.com/nihui/realcugan-ncnn-vulkan) |
| Real-ESRGAN | [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) | [xinntao/Real-ESRGAN-ncnn-vulkan](https://github.com/xinntao/Real-ESRGAN-ncnn-vulkan) |

HyVideo 的模型压缩包已随 [0.3.0 Release](https://github.com/IceKSener/HyVideo-Cpp/releases/tag/0.3.0) 发布，可按需下载后解压到程序目录，并覆盖 `models` 文件夹：

- [ZIP 模型包](https://github.com/IceKSener/HyVideo-Cpp/releases/download/0.3.0/HyVideo_models.RIFE.RealCUGAN.RealESRGAN.zip)
- [7z 模型包](https://github.com/IceKSener/HyVideo-Cpp/releases/download/0.3.0/HyVideo_models.RIFE.RealCUGAN.RealESRGAN.7z)

如果不使用 Release 模型包，也可以自行准备与 ncnn 兼容的模型文件，并按以下路径放置：

- RIFE：`models/RIFE/<模型名>/`，需要模型对应的 `.param` 和 `.bin` 文件（例如 `flownet.param`、`flownet.bin`）。
- Real-CUGAN：`models/RealCUGAN/<模型名>/` 下按放大倍数和降噪模式放置模型，例如 `models/RealCUGAN/models-nose/up2x-no-denoise.param` 和 `.bin`。
- Real-ESRGAN：`models/RealESRGAN/<模型名>/` 下放置 `.param` 和 `.bin`；`realesr-animevideov3` 的文件名会带上放大倍数，例如 `realesr-animevideov3-x2.param` 和 `.bin`。

模型名需与配置中的 `model` 一致。GPU 配置还可通过 `gpu_index` 选择设备。

## 构建

先安装 FFmpeg 开发包和 ncnn，并确保 CMake 能找到它们。Linux 示例（按发行版调整 FFmpeg 包名及 ncnn 安装路径）：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j
```

可执行文件输出到仓库的 `bin/HyVideo`。配置文件位于运行目录下的 `configs/`，因此建议从仓库根目录运行程序。

Windows 使用 Visual Studio / MSVC 生成器构建。除 ncnn 外，需要设置 `FFMPEG_ROOT` 指向 FFmpeg 开发包目录，该目录应包含 `include`、`lib` 和 `bin`：

```powershell
cmake -S . -B build -DFFMPEG_ROOT="C:/path/to/ffmpeg"
cmake --build build --config Release
```

## 使用方法

命令行任务以冒号开头：

```text
HyVideo [全局选项] :任务[:参数[=值]...] 输入视频...
```

支持的任务为 `calc` 和 `transcode`。输入路径放在任务参数之后。常用全局选项：

- `-t N` / `--thread N`：设置 CPU 线程数。
- `-n` / `--no-strict`：出错后继续执行后续任务。
- `-v` / `--verbose`：所有任务打印更详细的输出，也可以单独在任务中使用`v`或`verbose`参数。

### 计算帧间评分

```bash
./HyVideo :calc:type=ssim input.mp4
```

`type` 可选 `mse`（默认）、`ssim`、`bhis`。`verbose`参数在计算完成后打印判断为转场和静帧的帧号与时间戳。可用 `static` 和 `cut` 参数覆盖静帧/转场判断阈值，例如：

```bash
./HyVideo :calc:type=ssim:verbose:static=0.995:cut=-0.2 input.mp4
```

评分写入 `input.mp4.scob`。对于 RIFE 自动处理流程，先计算评分，再在插帧配置中设置 `"process": true`，随后使用相同输入视频进行转码。若评分文件不存在或无法读取，程序会记录提示并继续补帧，不应用评分过滤。

### 转码、补帧和超分

转码任务通过 `conf_in` 选择帧处理配置，通过 `conf_out` 选择输出配置。配置名可以是文件名（不带 `.json`）；程序会在 `configs/` 子目录中查找：

```bash
./bin/HyVideo :transcode:conf_in=examIN-RIFE:conf_out=examOUT input.mp4
```

仓库自带的示例配置：

- `configs/in/examIN-RIFE.json`：RIFE 补帧示例，目标帧率为 60。
- `configs/in/examIN-CUGAN.json`：Real-CUGAN 2 倍超分示例。
- `configs/in/examIN-ESRGAN.json`：Real-ESRGAN 超分示例。
- `configs/out/examOUT.json`：H.264 / yuv420p 输出示例，CRF 为 23。

修改输入配置中的 `"enable"`、`"engine"`、`"model"`、`"scale"`、`"target_fps"` 等字段以调整处理方式。RIFE 的自动评分过滤需显式启用：

```json
{
  "type": "in",
  "interpolation": {
    "enable": true,
    "engine": "rife",
    "use_gpu": true,
    "model": "rife-v4.22-lite",
    "process": true,
    "target_fps": 60
  }
}
```

输出配置的 `targets` 数组可以包含多个输出目标。每个目标支持 `coder`、`crf`、`format`、`pix_fmt`、`ext`、`maxw`、`maxh` 和 `faststart`；例如 `"crf": 23` 设置编码器的 CRF 参数。不同编码器对 CRF 的支持和取值范围可能不同。

也可以在一次调用中连续指定多个任务，每个任务的输入文件紧跟在该任务之后：

```bash
./bin/HyVideo :calc:type=mse input-a.mp4 :transcode:conf_in=examIN-RIFE:conf_out=examOUT input-a.mp4
```

## 配置与路径说明

- 模板输入（帧处理）、输出配置文件位于`configs/in`和`config/out`下，可复制并自定义修改。
- 输入、输出配置均为 JSON；输入配置使用 `"type": "in"`，输出配置使用 `"type": "out"`。
- 支持通过配置中的 `import` 数组导入其他配置。
- 模型目录和配置目录均按程序当前工作目录解析；请从项目目录运行，或确保对应目录位于工作目录中。
- 转码输出会根据配置的 `ext` 设置扩展名；同名输出文件会自动追加序号，避免覆盖。