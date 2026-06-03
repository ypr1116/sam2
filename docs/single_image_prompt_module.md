# 单图像 prompt 分割实验模块

## 功能定位

本模块面向 **单张图片上的交互式 prompt 分割实验**：用户提供一张图片，并在 JSON 配置中为一个或多个对象定义点、框、正负点修正等 prompt。脚本会复用同一张图的 SAM 2 image embedding，对每个对象执行一轮或多轮预测，最后为每个对象输出：

- `final_mask.png`：最终二值 mask。
- `final_overlay.png`：最终 mask 与原图的叠加可视化。
- `final_cutout.png`：以最终 mask 作为 alpha 通道的抠图 PNG。
- `summary.json`：对象级预测摘要。
- `round_xx_mask.png` / `round_xx_overlay.png`：每轮 refinement 的中间结果。

该模块只新增 `scripts/`、`configs/` 和 `docs/` 文件，不修改 `sam2/modeling` 下的核心模型代码，适合作为理解 SAM 2 promptable segmentation 流程的实验入口。

## Image Encoder 输入输出

在 `SAM2ImagePredictor.set_image(image)` 中，输入图片需要是 RGB 格式，通常为 `H x W x 3` 的 `numpy.ndarray`，像素值范围为 `[0, 255]`。Predictor 会将图片 resize / normalize 到模型需要的输入形式，然后调用 SAM 2 的 image encoder 计算图像特征。

对单图像预测而言，主要输出会缓存在 predictor 内部：

- `image_embed`：低分辨率的图像语义 embedding，供 mask decoder 与 prompt embedding 结合使用。
- `high_res_feats`：多层高分辨率特征，用于帮助 mask decoder 生成更细的边界和空间细节。

可以运行 `scripts/inspect_image_encoder_io.py` 查看原图尺寸、device、`image_embed` shape、各层 `high_res_feats` shape 以及 dtype。

## Prompt Encoder 的作用

Prompt Encoder 负责把用户交互信号转换为模型可用的 prompt embedding。本实验配置支持：

- 正点：`label=1`，表示“目标对象应该包含这里”。
- 负点：`label=0`，表示“目标对象不应该包含这里”。
- 框：`[x1, y1, x2, y2]`，表示目标对象大致所在区域。
- 上一轮的 `low_res_masks`：作为下一轮 refinement 的 `mask_input`，表达“在上一轮 mask 基础上继续修正”。

在 SAM 2 内部，点和框会变成 sparse prompt embeddings，mask input 会变成 dense prompt embeddings。二者共同告诉 mask decoder 当前要分割的对象和用户想要的修正方向。

## Mask Decoder 的作用

Mask Decoder 将 image encoder 产生的图像特征与 prompt encoder 产生的 prompt embedding 融合，输出候选 mask、每个候选 mask 的质量预测分数，以及可用于下一轮交互的低分辨率 mask logits。

当启用 `--multimask-output` 时，一轮 prompt 可能返回多个候选 mask。实验脚本会选择 score 最高的候选 mask 作为该轮最佳结果，并保存对应的中间结果。

## 为什么同一张图可以通过不同 prompt 得到不同对象 mask

SAM 2 的单图像流程会先对整张图片计算一次 image embedding。这个 embedding 描述了图片中的视觉内容，但并不固定指定“要分割哪个对象”。不同的 prompt 会在同一份 image embedding 上提供不同的空间约束和语义指向，例如：

- 点击汽车上的正点会让 mask decoder 倾向输出汽车。
- 点击行人上的正点会让 mask decoder 倾向输出行人。
- 给出包围某个物体的 box 会限制 mask decoder 关注该区域。
- 添加负点可以排除误分割区域。

因此，同一张图的 image embedding 可以被多个对象、多个 prompt 复用，从而高效得到不同对象的 mask。

## 多轮 prompt refinement 逻辑

本实验脚本对每个 object 顺序执行 `rounds`：

1. 第一轮使用 JSON 中的点或框 prompt 调用 `predictor.predict(...)`。
2. 从该轮返回的候选 mask 中选择 score 最高的 mask。
3. 保存该轮的 `round_xx_mask.png` 和 `round_xx_overlay.png`。
4. 将该轮最佳候选对应的 `low_res_masks[selected:selected+1]` 保存为下一轮的 `mask_input`。
5. 下一轮在新点 / 新框 prompt 的同时传入上一轮 `mask_input`，让模型基于历史结果继续修正。
6. 最后一轮的最佳 mask 作为该 object 的最终输出。

这种逻辑模拟了交互式分割中的“先粗选，再用正负点修正”的流程。

## 如何运行实验脚本

### 1. 准备图片和 prompt 配置

示例 prompt 配置位于：

```bash
configs/demo_single_image_prompts.json
```

如果需要完整推理，请先把测试图片放到例如：

```bash
assets/test_images/example.jpg
```

然后根据图片坐标修改 JSON 中的点和框。

### 2. 查看 Image Encoder 输出

```bash
python scripts/inspect_image_encoder_io.py \
  --image assets/test_images/example.jpg \
  --device auto \
  --output-dir outputs/debug_encoder_example
```

也可以使用 `--output outputs/image_encoder_io_summary.json` 直接指定 JSON 文件路径。默认使用：

- checkpoint：`checkpoints/sam2.1_hiera_tiny.pt`
- model config：`configs/sam2.1/sam2.1_hiera_t.yaml`

脚本会在终端打印 encoder 输出信息，并保存到：

```bash
outputs/image_encoder_io_summary.json
```

### 3. 运行单图像 prompt 分割

```bash
python scripts/run_single_image_prompt.py \
  --image assets/test_images/example.jpg \
  --config configs/demo_single_image_prompts.json \
  --output-dir outputs \
  --device auto \
  --multimask-output
```

输出目录结构示例：

```text
outputs/example/
  summary.json
  example_result_overview.png
  object_1/
    round_01_mask.png
    round_01_overlay.png
    round_02_mask.png
    round_02_overlay.png
    final_mask.png
    final_overlay.png
    final_cutout.png
    summary.json
  object_2/
    round_01_mask.png
    round_01_overlay.png
    final_mask.png
    final_overlay.png
    final_cutout.png
    summary.json
```

其中 `<image_name>_result_overview.png` 是总览图：每个 object 一行，依次展示带 prompt 标注的原图、最终 overlay、最终 cutout 和最终 mask，并标注 object name 与 score。

### 4. CPU / CUDA 行为

- `--device auto`：有 CUDA 时使用 CUDA，否则使用 CPU。
- `--device cpu`：强制 CPU，便于无 GPU 环境验证。
- `--device cuda`：强制 CUDA；如果当前环境没有 CUDA，会直接报错。
- CUDA 模式下脚本会使用 `torch.autocast("cuda", dtype=torch.bfloat16)`；CPU 模式下不启用 autocast。
