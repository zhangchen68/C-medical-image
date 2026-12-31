# C++ / LibTorch BraTS 二维 U-Net 训练

U-Net、训练循环、推理和测试集评估都使用 C++17 与 LibTorch。附带的导出脚本只在已安装的 3D Slicer Python 控制台中运行，用来读取 BraTS 的 NIfTI 三维文件并保存配对 PNG；不需要另装或启动独立 Python 环境。

这个入门版本使用 T1ce 单通道 MRI，标签为二值全肿瘤（`seg > 0`）。它把三维病例按轴向切片导出，并按患者划分训练、验证和测试集；这是二维模型，不区分 BraTS 的肿瘤子区域。

## 1. 把 C++ 文件复制到现有项目

将本目录中的文件复制到 `D:\CppMedicalImageSegmentation`：

- 用本目录的 `CMakeLists.txt` 替换项目中的同名文件。
- 将 `include\unet2d.h` 复制到项目的 `include` 文件夹；没有该文件夹就新建。
- 将 `src\train_unet.cpp`、`src\predict_unet.cpp`、`src\evaluate_unet.cpp` 复制到项目的 `src` 文件夹。
- 保留现有的 `src\main.cpp` 和图片文件。

## 2. 在 3D Slicer 导出 BraTS 切片

脚本当前使用之前找到的数据集路径：

`D:\paper_code_test\SegMamba-V2-main\brats23\data\raw_data\ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData`

如果电脑上的位置不同，先用文本编辑器打开 `prepare_brats_slices_in_slicer.py`，修改开头的 `INPUT_DIR`。然后把脚本复制到 `D:\CppMedicalImageSegmentation`。在 3D Slicer 打开 **View → Python Interactor**，粘贴并回车：

```python
exec(open(r"D:\CppMedicalImageSegmentation\prepare_brats_slices_in_slicer.py", encoding="utf-8").read())
```

脚本会创建 `data2d\train`、`data2d\val` 和 `data2d\test`，每个目录下都有配对的 `images` 和 `masks`。每个病例会导出所有含肿瘤切片，以及最多 10 张无肿瘤切片。全数据集有上千个病例，导出需要等待；Slicer 控制台出现 `Export complete` 才表示完成。

## 3. 配置并编译

打开 **Developer Command Prompt for VS 2026**，逐行运行：

```bat
cd /d D:\CppMedicalImageSegmentation
cmake -S . -B build -A x64 -DCMAKE_PREFIX_PATH=D:\libtorch
cmake --build build --config Release --target TrainTumorUNet PredictTumorUNet EvaluateTumorUNet
```

如果 CMake 提示找不到 OpenCV，在第一条配置命令末尾加上你原项目成功使用的 OpenCV CMake 路径。例如，若 `D:\opencv\build` 中存在 `OpenCVConfig.cmake`，可加 `-DOpenCV_DIR=D:\opencv\build`。

## 4. 先短跑训练

仍在同一个命令窗口中，添加运行时 DLL 路径，然后先训练 2 轮检查流程：

```bat
set "PATH=D:\libtorch\lib;D:\opencv\build\x64\vc16\bin;%PATH%"
build\Release\TrainTumorUNet.exe data2d 2 2
```

末尾两个数字分别是训练轮数和批次大小。8 GB 显卡先用批次大小 2。如果显示 `Device: CPU`，程序能运行，但 LibTorch 没有启用 CUDA。短跑完成后，再把轮数调高，例如：

```bat
build\Release\TrainTumorUNet.exe data2d 20 2
```

实际耗时取决于显卡速度和导出的切片数量。验证集 Dice 最好的模型会保存到 `data2d\checkpoints\best_unet2d.pt`。

## 5. 评估独立测试集

```bat
build\Release\EvaluateTumorUNet.exe data2d data2d\checkpoints\best_unet2d.pt
```

它会报告患者留出测试集上的总体 Dice。要看单张测试切片的分割图，可将下面的文件名替换成测试集 `images` 和 `masks` 中都存在的同一个名字：

```bat
build\Release\PredictTumorUNet.exe data2d\checkpoints\best_unet2d.pt data2d\test\images\CASE_SLICE.png data2d\test\masks\CASE_SLICE.png
```

预测程序会在当前目录保存 `unet_prediction.png` 和 `unet_overlay.png`，并打印这张切片的 Dice。
