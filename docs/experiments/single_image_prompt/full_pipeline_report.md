# SAM2 单图像 Prompt 分割模块全流程验证报告

运行日期：2026-06-03（UTC）

## 1. 本次运行环境

| 项目 | 结果 |
|---|---|
| Python | Python 3.12.13 |
| PyTorch | 2.12.0+cu130 |
| CUDA 可用 | False |
| 仓库最近提交 | `2da2798 Merge pull request #1 from ypr1116/codex/add-single-image-prompt-segmentation-module` |
| checkpoint | `checkpoints/sam2.1_hiera_tiny.pt`（存在） |
| model config | `configs/sam2.1/sam2.1_hiera_t.yaml` |
| 实际推理 device | `cpu`（`--device auto` 因 CUDA 不可用解析为 CPU） |

本次未联网下载权重，且未修改 `sam2/modeling` 下的核心模型代码。

## 2. 环境与仓库状态检查记录

```text
$ python -V
Python 3.12.13

$ python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
2.12.0+cu130
False

$ git status --short
<clean before this report/config change>

$ git log --oneline -5
2da2798 Merge pull request #1 from ypr1116/codex/add-single-image-prompt-segmentation-module
8d68a20 Remove binary artifacts from prompt experiment docs
2b90b9f remove `.pin_memory()` in `obj_pos` of `SAM2Base` to resolve and error in MPS (#495)
722d1d1 patch for the case of `offload_state_to_cpu=True` in the new `SAM2VideoPredictor` (#490)
393ae33 SAM 2 Update 12/11/2024 -- full model compilation for a major VOS speedup and a new SAM2VideoPredictor to better handle multi-object tracking (#486)
```

## 3. 脚本与配置文件存在性检查

| 文件 | 状态 |
|---|---|
| `scripts/inspect_image_encoder_io.py` | 存在 |
| `scripts/run_single_image_prompt.py` | 存在 |
| `configs/demo_truck_prompts.json` | 存在 |
| `configs/demo_cars_prompts.json` | 存在 |
| `configs/demo_single_image_prompts.json` | 存在 |
| `configs/demo_groceries_prompts.json` | 本次新增 |
| `docs/single_image_prompt_module.md` | 存在 |

## 4. Image Encoder 输入输出总结

运行命令：

```bash
python scripts/inspect_image_encoder_io.py \
  --image notebooks/images/truck.jpg \
  --output-dir outputs/debug_encoder_truck
```

输出摘要路径：`outputs/debug_encoder_truck/image_encoder_io_summary.json`

| 项目 | 结果 |
|---|---|
| 输入图像 | `notebooks/images/truck.jpg` |
| 原图尺寸 | H=1200, W=1800 |
| 输入图像格式 | RGB，HWC numpy array，像素值范围 `[0, 255]` |
| 预处理后输入 tensor 形状 | `1 x 3 x 1024 x 1024`（SAM2Transforms resize 到模型 `image_size=1024` 后加 batch 维） |
| device | `cpu` |
| `image_embed` | shape=`[1, 256, 64, 64]`, dtype=`torch.float32` |
| `high_res_feats[0]` | shape=`[1, 32, 256, 256]`, dtype=`torch.float32` |
| `high_res_feats[1]` | shape=`[1, 64, 128, 128]`, dtype=`torch.float32` |

这些输出在单图像 prompt 分割主链路中的用途：

- `image_embed [1, 256, 64, 64]`：作为 Mask Decoder 的主图像 embedding，结合 Prompt Encoder 输出的 sparse/dense prompt embedding 进行 cross-attention 和 mask 预测。
- `high_res_feats`：作为高分辨率特征传给 Mask Decoder，用于恢复边界与细节，帮助从低分辨率 mask logits 上采样到原图尺寸。
- Prompt 坐标会从原图坐标归一化/映射到模型输入分辨率；box prompt 会被转换为两个角点 token；point prompt 会携带前景/背景 label。
- 多轮 refinement 中，上一轮返回的 `low_res_masks` 会作为下一轮 `mask_input`，进入 Prompt Encoder 的 dense mask prompt 分支，以便在已有 mask 基础上继续校正。

## 5. 三组单图像 Prompt 分割实验

### 5.1 运行命令

```bash
python scripts/run_single_image_prompt.py \
  --image notebooks/images/truck.jpg \
  --config configs/demo_truck_prompts.json \
  --output-dir outputs/single_image_prompt_truck \
  --device auto \
  --multimask-output

python scripts/run_single_image_prompt.py \
  --image notebooks/images/cars.jpg \
  --config configs/demo_cars_prompts.json \
  --output-dir outputs/single_image_prompt_cars \
  --device auto \
  --multimask-output

python scripts/run_single_image_prompt.py \
  --image notebooks/images/groceries.jpg \
  --config configs/demo_groceries_prompts.json \
  --output-dir outputs/single_image_prompt_groceries \
  --device auto \
  --multimask-output
```

### 5.2 结果表格

| image | object | prompt type | score | 输出目录 | 简短观察 |
|---|---|---:|---:|---|---|
| truck.jpg | truck_whole | box | 0.987166 | `outputs/single_image_prompt_truck/truck/truck_whole` | 大 box 能稳定圈出整辆卡车主体，mask 面积最大。 |
| truck.jpg | front_wheel | point | 0.953972 | `outputs/single_image_prompt_truck/truck/front_wheel` | 单点 prompt 聚焦前轮局部目标。 |
| truck.jpg | rear_wheel | point | 0.854569 | `outputs/single_image_prompt_truck/truck/rear_wheel` | 单点可区分后轮，但相似/遮挡部位分数低于前轮。 |
| cars.jpg | left_car | box | 0.967454 | `outputs/single_image_prompt_cars/cars/left_car` | 左车可通过单独 box 与右车区分。 |
| cars.jpg | right_car | box | 0.982572 | `outputs/single_image_prompt_cars/cars/right_car` | 右车 box 得到最高车类目标分数，说明 box 对大目标边界约束有效。 |
| cars.jpg | left_headlight_or_front_part | point | 0.903629 | `outputs/single_image_prompt_cars/cars/left_headlight_or_front_part` | point prompt 更容易得到局部部件，而非整车。 |
| groceries.jpg | grocery_bags_group | box | 0.884259 | `outputs/single_image_prompt_groceries/groceries/grocery_bags_group` | 大目标 box 可分割购物袋组，但袋子之间边界/遮挡使置信度低于车辆示例。 |
| groceries.jpg | leafy_greens_package | point | 0.954469 | `outputs/single_image_prompt_groceries/groceries/leafy_greens_package` | 单点命中小的绿色包装/蔬菜区域，mask 面积小且分数较高。 |
| groceries.jpg | left_paper_bag_refined | point -> point(+/-) refinement | 0.984036 | `outputs/single_image_prompt_groceries/groceries/left_paper_bag_refined` | 第二轮加入正点和负点后，score 从 0.939800 提升到 0.984036，更好地排除相邻袋子。 |

## 6. 自动输出检查

对 `truck`、`cars`、`groceries` 三组实验均确认生成：

- 顶层 `summary.json`
- 每个 object 的 `final_mask.png`
- 每个 object 的 `final_overlay.png`
- 每个 object 的 `final_cutout.png`
- 每张图的 `result_overview.png`
- 脚本原生生成的 `{image_stem}_result_overview.png`

所有图片结果只保存在 `outputs/`，未加入 Git。

## 7. 关键结论

1. **box prompt 更适合大目标**：truck/cars/groceries 的大目标都使用 box prompt，能给模型明确的空间范围，尤其适合整车、购物袋组这类占画面面积较大的对象。
2. **point prompt 更容易得到局部目标**：truck 轮子、cars 前灯/前部件、groceries 小绿色包装都使用 point prompt，结果倾向围绕点击点附近的语义或实例局部展开。
3. **多个相似对象可通过不同 prompt 区分**：cars 中左右两辆车使用不同 box 后能分别输出；truck 中前后轮使用不同点也能区分，但相似结构与局部遮挡会影响分数。
4. **多轮 refinement 的作用**：第一轮得到初始 mask 和 `low_res_masks`；第二轮把上一轮 low-res logits 作为 mask input，同时加入新的正/负点，引导模型保留目标区域并排除相邻干扰。groceries 的 `left_paper_bag_refined` 分数从 0.939800 提升到 0.984036，说明 refinement 对交互修正很有价值。
5. **当前脚本对“用户交互式分割”的意义**：`run_single_image_prompt.py` 已经把“加载图像 -> 编码图像 -> 接收多轮 prompt -> 选择最佳候选 -> 保存 mask/overlay/cutout/summary”的交互式分割核心链路固化为可复现实验。后续只需要把 JSON prompt 输入替换成 UI 点击/框选事件，就可以迁移到半自动/交互式标注流程。

## 8. 明天深入学习路线

建议按下面顺序阅读代码和实验结果：

1. **SAM2ImagePredictor 主链路**
   - 从 `set_image(image)` 理解图像预处理、backbone forward、feature 缓存。
   - 从 `predict(...)` 理解 point/box/mask prompt 如何进入 `_prep_prompts` 和 `_predict`。
2. **build_sam2 构建模型**
   - 跟踪 config 与 checkpoint 如何实例化 SAM2Base、加载权重、设置 eval/device。
3. **Image Encoder**
   - 重点看输入 tensor 形状、backbone 多尺度输出、`image_embed` 与 `high_res_feats` 的构造。
4. **Prompt Encoder**
   - 重点看 point/box sparse embedding、mask input dense embedding、`no_mask_embed`。
5. **Mask Decoder**
   - 重点看 image embedding、prompt embedding、dense PE、high-res features 如何共同预测 `low_res_masks` 和 IoU score。
6. **low_res_masks 如何参与 refinement**
   - 观察 `run_single_image_prompt.py` 每轮把 selected `low_res_masks[selected:selected+1]` 作为下一轮 `mask_input` 的逻辑。
   - 对比 `left_paper_bag_refined` 第一轮和第二轮 score/面积/overlay。
7. **进入 Video Predictor 和 memory 机制**
   - 在理解单图像 predictor 后，再看 `SAM2VideoPredictor` 如何把对象 mask 编码进 memory，如何跨帧传播，如何处理多对象、frame state、memory attention 与 correction click。

## 9. 结果图片路径

### truck

- `outputs/single_image_prompt_truck/truck/result_overview.png`
- `outputs/single_image_prompt_truck/truck/truck_result_overview.png`
- `outputs/single_image_prompt_truck/truck/truck_whole/final_mask.png`
- `outputs/single_image_prompt_truck/truck/truck_whole/final_overlay.png`
- `outputs/single_image_prompt_truck/truck/truck_whole/final_cutout.png`
- `outputs/single_image_prompt_truck/truck/front_wheel/final_mask.png`
- `outputs/single_image_prompt_truck/truck/front_wheel/final_overlay.png`
- `outputs/single_image_prompt_truck/truck/front_wheel/final_cutout.png`
- `outputs/single_image_prompt_truck/truck/rear_wheel/final_mask.png`
- `outputs/single_image_prompt_truck/truck/rear_wheel/final_overlay.png`
- `outputs/single_image_prompt_truck/truck/rear_wheel/final_cutout.png`

### cars

- `outputs/single_image_prompt_cars/cars/result_overview.png`
- `outputs/single_image_prompt_cars/cars/cars_result_overview.png`
- `outputs/single_image_prompt_cars/cars/left_car/final_mask.png`
- `outputs/single_image_prompt_cars/cars/left_car/final_overlay.png`
- `outputs/single_image_prompt_cars/cars/left_car/final_cutout.png`
- `outputs/single_image_prompt_cars/cars/right_car/final_mask.png`
- `outputs/single_image_prompt_cars/cars/right_car/final_overlay.png`
- `outputs/single_image_prompt_cars/cars/right_car/final_cutout.png`
- `outputs/single_image_prompt_cars/cars/left_headlight_or_front_part/final_mask.png`
- `outputs/single_image_prompt_cars/cars/left_headlight_or_front_part/final_overlay.png`
- `outputs/single_image_prompt_cars/cars/left_headlight_or_front_part/final_cutout.png`

### groceries

- `outputs/single_image_prompt_groceries/groceries/result_overview.png`
- `outputs/single_image_prompt_groceries/groceries/groceries_result_overview.png`
- `outputs/single_image_prompt_groceries/groceries/grocery_bags_group/final_mask.png`
- `outputs/single_image_prompt_groceries/groceries/grocery_bags_group/final_overlay.png`
- `outputs/single_image_prompt_groceries/groceries/grocery_bags_group/final_cutout.png`
- `outputs/single_image_prompt_groceries/groceries/leafy_greens_package/final_mask.png`
- `outputs/single_image_prompt_groceries/groceries/leafy_greens_package/final_overlay.png`
- `outputs/single_image_prompt_groceries/groceries/leafy_greens_package/final_cutout.png`
- `outputs/single_image_prompt_groceries/groceries/left_paper_bag_refined/final_mask.png`
- `outputs/single_image_prompt_groceries/groceries/left_paper_bag_refined/final_overlay.png`
- `outputs/single_image_prompt_groceries/groceries/left_paper_bag_refined/final_cutout.png`

## 10. 代码质量检查

```text
$ python -m py_compile scripts/inspect_image_encoder_io.py scripts/run_single_image_prompt.py
<passed>
```
