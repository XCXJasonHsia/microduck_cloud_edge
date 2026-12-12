# 端云协同控制

端侧运行 MuJoCo 和 ONNX 策略，规划服务通过 WebSocket 接收头部图像与运动状态，调用可替换的模型后返回短时速度命令。网络与 JPEG 编码运行在后台线程，只有仿真主线程修改策略。无需重新训练。

## 安装与启动

在 Linux / WSL 环境和仓库根目录执行。`local` 依赖组包含本地仿真推理、端侧通信和规划服务所需依赖。训练依赖仍保留在项目主依赖中。

规划服务与仿真共享 `.venv`。使用 `--only-group local` 跳过项目的训练主依赖，普通 `--group local` 会同时安装主依赖。

```bash
uv sync --only-group local --no-install-project
```

先在第一个终端启动固定动作服务。

```bash
bash bash/planning.sh --config configs/edge_cloud/mock.yaml
```

第二个终端启动仿真。Mock 无论任务文字是什么，都只执行一次 0.05 m/s、0.5 秒的前进，然后停止并结束任务，用来验证传输和执行。

```bash
bash bash/scene.sh complete --planner-url ws://127.0.0.1:8000/ws/robot --task '缓慢前进一小段，然后停止'
```

也可以使用现有的其他启动脚本追加相同参数。需要可用的行走 ONNX 文件。摄像头默认打开，自动控制不支持 `--no-camera` 或 `--record`。窗口打开后自动开始任务。终端中的任意按键会取消自动控制，再交给原有键盘逻辑处理。恢复自动控制需要重新启动仿真。

## DeepSeek 配置

本地已准备 `configs/edge_cloud/deepseek.local.yaml`。如果是新克隆的仓库，先复制示例。

```bash
cp configs/edge_cloud/deepseek.example.yaml configs/edge_cloud/deepseek.local.yaml
```

将私有 YAML 中的 `api_key` 填为自己的密钥。此文件被 Git 忽略，示例文件应保持空密钥。也可以保持 YAML 为空，并设置 `DEEPSEEK_API_KEY` 环境变量。

```yaml
backend:
  type: openai_compatible
  base_url: https://api.deepseek.com
  model: deepseek-flash
  api_key: "在这里填写密钥"
  api_key_env: DEEPSEEK_API_KEY
  supports_images: true
  timeout_s: 20
```

停止 Mock 服务后启动 DeepSeek 服务，再运行相同仿真命令。

```bash
bash bash/planning.sh
```

脚本默认使用 `configs/edge_cloud/deepseek.local.yaml`，自动进入仓库根目录并设置 `PYTHONPATH`，通过 `uv run --only-group local` 安装或同步依赖后启动。支持传入 `--config`、`--host`、`--port` 和 `--help`，例如 `bash bash/planning.sh --port 8001`。

先测试明确的相对运动任务，再测试“朝画面中的红色物体转向”。每次观察都会调用模型并可能产生费用。模型名、图像支持和账号权限应与服务提供方保持一致。当前官方视觉文档为 https://api-docs.deepseek.com/guides/vision/ 。

自部署的兼容服务可以修改 `base_url`（通常以 `/v1` 结束）、`model` 和 `api_key`。无鉴权的本地服务可填任意非空占位值。如果模型仅支持文本，设置 `supports_images: false`，此时不具备视觉规划能力。其他协议可以新增具有 `async plan(observation)` 方法的后端。

## 执行约定

- 支持 `move`、`wait`、`stop`。速度采用现有策略的身体坐标系，单位为 m/s 和 rad/s，持续时间大于零且最多两秒。
- 每轮仅一个观察和一个动作。动作执行完毕后等待新摄像头帧，上传上一轮结果及实际身体速度、IMU 角速度，不上传场景物体真值坐标。
- 模型结果经过 Pydantic 校验和当前策略速度范围校验。越界指令会拒绝，错误回复会延迟两秒后重新观察。
- 指令绑定会话、任务和观察编号。默认超过 30 秒的观察回复失效，可用 `--planner-max-age` 调整。模型 HTTP 请求默认超时 20 秒。
- 动作按仿真时间结束，墙钟还提供持续时间加一秒的看门狗。WebSocket 协议 ping/pong 每五秒检测连接，检测到断线后停止当前动作。断线检测并非瞬时，但单个动作仍受到最长两秒限制。
- 模型等待期间速度归零，ONNX 平衡控制继续运行。停止表示零速度目标，机器人实际站立效果由策略决定。
- `task_complete: true` 必须配合 `stop`，收到后结束自动规划。取消或人工接管后忽略晚到回复。

服务提供 `/health` 和 `/ws/robot`。默认仅监听本机，API Key 仅保存在规划服务。部署到远程服务器时需要配置 HTTPS/WSS、访问鉴权和网络访问限制，当前内置服务用于本机原型验证。

当前实现不包含可靠路径搜索、单目测距或独立的避障控制器。视觉任务能否成功需要在场景中实测。控制台显示接受、拒绝和完成结果，服务端记录执行状态，不记录图片或密钥。

## 测试

```bash
PYTHONPATH=src uv run --only-group local --with pytest pytest tests/test_edge_cloud.py -q
```

测试覆盖不合法动作、速度越界、观察过期、错配回复、动作到期、断线和人工接管，并启动真实 localhost WebSocket 服务完成 Mock 图像上传和动作反馈闭环。
