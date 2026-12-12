# Microduck 室内场景

在 WSL 的仓库根目录运行。使用项目现有的 Python 3.12 CPU 环境。无需训练端依赖。原来的 `bash/start.sh` 会直接启动平地仿真，运行以下命令前不用再执行它。

```bash
bash bash/scene.sh --list
bash bash/scene.sh complete --preview
bash bash/scene.sh complete --build-only
bash bash/scene.sh complete
```

预览默认暂停，在 **MuJoCo 窗口**按空格切换物理步进，R 重置到 STAND。预览没有平衡策略，开放物理后机器人可能摔倒。运行推理时改在 **终端** 按方向键、空格、G、Q。

最后一条命令重新生成场景，再调用原有的 `scripts/infer_policy.py`，默认加载 velstand 和 `--new-cmd-obs`。其他推理参数可直接追加。拾取近景建议使用

```bash
models=data/onnx/pollen-robotics/microduck-policies
bash bash/scene.sh pickup_test --ground-pick "$models/alpha_ground_pick.onnx"
```

也可以用已生成的 XML 自行启动，保留同一套键盘映射。

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
models=data/onnx/pollen-robotics/microduck-policies
python scripts/infer_policy.py --scene scenes/generated/pickup_test.xml \
  --walking "$models/alpha_walking.onnx" --new-cmd-obs \
  --ground-pick "$models/alpha_ground_pick.onnx"
```

G 触发低头和起身。现有 14 动作模型的嘴部目标由脚本单独设置，默认闭合。可追加 `--mouth 0.25` 测试固定开度（弧度）。`--mouth-wave` 只会周期性开合，不与 G 同步。没有自动抓取、吸附或成功判定。

## 保存双路视频

```bash
bash bash/scene.sh complete --save_video
bash bash/scene.sh --save_video pickup_test --camera-fps 10
bash bash/scene.sh complete --preview --save_video
```

每次运行在仓库的 `results/日期_时间_微秒/` 下新建两个 H.264 MP4 文件。输出路径会打印到终端。

- `mujoco.mp4` 跟随主窗口的视角单独渲染场景，不包含界面、文字和小窗。
- `camera.mp4` 保存头部 RGB 画面。深度图和 ToF 只用于显示。

两路均为 640×360，默认 15 FPS。两路使用同一时刻的机器人和物体位姿，按实际经过时间回放，渲染跟不上时重复上一帧。推理时在终端按 Q 或正常关闭窗口，等到终端打印 Saved 再打开文件。强制结束进程可能导致 MP4 不完整。

录制需要开启相机，不能与 `--no-camera` 同用。未传入 `--save_video` 时不启动编码器。旧环境可用 `uv sync --locked --only-group local --inexact` 安装随项目配置的 imageio-ffmpeg。

## 头部相机

推理和预览默认在右上角显示头部 RGB。控制仍使用原有的观测向量。可选的第二、第三幅图依次为深度和 8×8 ToF，越近越亮，超过 4 m 或 ToF 无有效回波显示为黑色。

```bash
bash bash/scene.sh complete --depth --tof
bash bash/scene.sh complete --preview --depth --tof
bash bash/start.sh --camera-fps 8
bash bash/scene.sh complete --no-camera
```

相机默认上限 15 帧/秒，渲染忙时跳帧。图像独立于 ONNX，未写入 `data.sensordata`。在推理循环的 `vision.update(data, viewer)` 后读取 `vision.latest` 可得到最近一帧，首帧完成前值为 `None`。关闭相机时 `vision` 为 `None`。帧时间 `time_s` 是采集时的仿真时间，画面可能落后于当前控制步。

单独运行 Python 时，在仓库根目录执行 `export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"`，使用项目虚拟环境。以下代码可直接读取同一个 MuJoCo 场景，需有可用的 OpenGL 上下文。

```python
from contextlib import closing
import mujoco as mj
from mjlab_microduck.sim.vision_monitor import HeadCamera

model = mj.MjModel.from_xml_path("scenes/generated/complete.xml")
data = mj.MjData(model)
with closing(HeadCamera(model, depth=True, tof=True)) as camera:
    mj.mj_resetDataKeyframe(model, data, model.key("STAND").id)
    mj.mj_forward(model, data)
    frame = camera.capture(data)
    print(frame.rgb.shape, frame.depth_m.shape, frame.tof_mm.shape)
    print(frame.position_m, -frame.rotation[:, 2], frame.fovy_deg)
```

构造相机时会在内存中修正朝向，之后再调用 `mj_forward`。相机视图的近裁剪面为 25 mm，用于避开镜筒。RGB 为 360×640×3 的 uint8 数组，深度为 float32 米，ToF 距离为毫米，`tof_status == 5` 表示有效。未开启的传感器字段为 `None`。原始 XML 不变。

## 布局与物理

| 布局 | 内容 |
| --- | --- |
| complete | 组合客厅、玩具和地形，出生点在房间中央，+X 朝向球和缓坡 |
| living_room | 沙发、桌子、椅子、书架、柜子、地毯 |
| playground | 可滚动的球、积木、圆柱、玩具环、骨头和小鸭子 |
| pickup_test | 近景，正前方 12.5 cm 放一根骨头，距离为试验起点 |
| terrain_test | +X 方向有 3°、5°、10°、15° 坡道，负 Y 侧有 5、10、20 mm 台阶，负 X 侧有减速带和起伏地面 |

所有物体由本地 MJCF 基础几何体或程序生成的高度场组成，无外部素材下载。房间 6 × 5 m，两侧低边界方便观察。玩具使用自由关节，环由八段胶囊构成。球半径 35 mm，保留 `ball_free` 供现有踢球逻辑使用。家具固定。所有场景使用原版 groundcontact 机器人。

编辑 `layouts/*.toml`，然后执行 `.venv/bin/python scripts/build_scene.py --all`。生成文件使用相对路径引用机器人网格，请保留在 `generated/` 原位。布局可以用 `include` 组合。位置和长度以米为单位，质量以千克为单位，`yaw_deg` 为绕 Z 轴旋转角度。家具位置以底部为准，玩具位置以各物体的局部原点为准。复制同一物品时须指定唯一名称，例如在 objects 列表加入

```toml
{asset="cube", name="cube_02", position=[0.45, 0.15, 0.014], mass=0.006, yaw_deg=30},
```

`assets/furniture.xml` 和 `assets/toys.xml` 分别提供固定物体和动态物体的 body 模板。动态物体的各 geom 须声明 mass。生成器按比例调整总质量，并将每个玩具的初始位姿追加到所有关键帧。MuJoCo 的 box size 为半长。新增房间材质、墙体或相机可调整 `assets/room.xml`。

在仓库根目录运行 `.venv/bin/python tests/test_local_scenes.py` 可检查默认布局的编译、机器人执行器、关键帧、地形高度和玩具运动。测试的采样位置对应随仓库提供的布局。
