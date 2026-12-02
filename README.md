# Odin1 椅子场景图构建（第一版）

一个基于 ROS 2 Humble 和 Odin1 rosbag 的轻量、离线场景图构建示例。当前只检测椅子，输出物体类别、三维位置、AABB 空间范围、跨帧实例 ID 和椅子间的 `near` 关系。

本版本强调可解释和可复现：不使用点云融合、CLIP、LLM 或端到端场景图网络。

## 处理流程

```text
离线读取 rosbag
→ YOLO11s-seg 检测椅子
→ FishPoly 模型将 odom 点云投影到图像
→ Z-buffer + 实例掩码提取椅子点
→ 稳健三维位置与 AABB
→ 使用 odometry 和相机外参统一到 odom
→ 中心距离门控 + 同帧一对一关联
→ 多次观测确认节点
→ JSON / JSONL / 俯视 PNG
```

`map` 不是必需的。当前 Odin1 bag 没有 `map`，因此统一使用 `odom`。直接相机 TF 频率较低且早于图像结束，程序使用完整覆盖 bag 的高低频 odometry 计算每帧 `odom → imu`，再从已有 `odom → camera_0` 求固定 `imu → camera_0` 外参。

## 输入要求

默认读取以下话题：

| 话题 | 类型 | 用途 |
| --- | --- | --- |
| `/odin1/image/compressed` | `sensor_msgs/msg/CompressedImage` | JPEG 彩色图 |
| `/odin1/cloud_slam` | `sensor_msgs/msg/PointCloud2` | `odom` 下的 xyz/rgb 点云 |
| `/odin1/odometry` | `nav_msgs/msg/Odometry` | 低频机体位姿 |
| `/odin1/odometry_highfreq` | `nav_msgs/msg/Odometry` | 高频机体位姿 |
| `/tf` | `tf2_msgs/msg/TFMessage` | 相机外参和其他静态变换 |

图像与点云按消息时间戳配对。标定文件采用 Odin1 驱动的 `cam_0: FishPoly` 格式。

## 环境与构建

依赖：Ubuntu 22.04、ROS 2 Humble、Python 3.10、OpenCV、NumPy、PyYAML、Ultralytics，以及已下载的 `yolo11s-seg.pt`。

将仓库放入 ROS 2 工作区后：

```bash
cd ~/sg_ws
rosdep install --from-paths scene_graph --ignore-src -r -y
python3 -m pip install -r scene_graph/requirements.txt
colcon build --symlink-install --packages-select bag_reader
source install/setup.bash
```

如果模型权重不在 `~/yolo11s-seg.pt`，运行时通过 `--weights` 指定。

## 运行

```bash
ros2 run bag_reader chair_graph \
  ~/bags/20261127_demo_layout_a/bag \
  --calibration ~/odin_ws/src/odin_ros_driver/config/calib.yaml \
  --weights ~/yolo11s-seg.pt \
  --output ~/bags/20261127_demo_layout_a/chair_graph \
  --stride 10 \
  --debug
```

也可以直接运行源码：

```bash
python3 bag_reader/bag_reader/chair_scene_graph.py BAG_PATH \
  --calibration CALIB_YAML --weights YOLO11S_SEG_PT --output OUTPUT_DIR
```

### 主要参数

| 参数 | 默认值 | 含义 |
| --- | ---: | --- |
| `--stride` | 10 | 每隔多少张图像处理一次；10 Hz 图像下约为 1 Hz |
| `--confidence` | 0.5 | YOLO 椅子检测置信度阈值 |
| `--association-distance` | 0.8 | `odom` 中位置关联门控，单位米 |
| `--min-observations` | 2 | 节点确认所需观测次数 |
| `--near-distance` | 0.6 | 椅子 AABB 地面投影最小距离的 near 阈值 |
| `--start / --end` | 全序列 | 按图像索引限制处理范围，便于调试 |
| `--include-tentative` | 关闭 | 是否将候选节点也写入主图 |
| `--debug` | 关闭 | 保存逐帧检测与点云投影检查图 |

## 输出

```text
OUTPUT_DIR/
├── scene_graph.json       # 当前场景图：objects + edges
├── observations.jsonl     # 每次有效三维观测及关联候选
├── scene_graph.png        # odom XY 俯视图
├── calib.yaml             # 本次标定副本
└── debug/                 # 可选：逐帧检查图
```

节点包含稳定 ID、类别、`odom` 位置、位置定义、AABB、观测状态和观测计数。边包含 source、target、谓词、参考系、计算方法、阈值和距离证据。原始图像、掩码和大型点云不作为默认输出；完整数据仍由输入 bag 保存。

## 示例结果

`examples/demo_layout_a/` 保存一份小型 JSON 和俯视图，不含原始 bag。

使用 49.55 秒 `demo_layout_a` bag、stride 10 的实测结果：

- 51 个检测时刻，覆盖首尾帧；
- 143 条有效三维观测；
- 7 个确认椅子节点；
- 2 条椅子间 `near` 边；
- 两把主要椅子分别保持 51 和 50 次观测。

这些数字用于验证自动化流程，不代表已完成真值精度评测。远处背景椅子也会入图，个别 AABB 仍受稀疏点云或背景点影响。

## 当前边界与后续方向

- 当前只处理椅子；远处物体不主动删除，以保留场景完整性。
- 关联只使用类别、位置和简单的一对一分配，尚未使用 OBB、点云形状或 CLIP。
- `near` 只基于椅子 AABB 的 XY 距离；左右、前后、支撑和包含关系尚未实现。
- 后续可增加节点位置波动、点云质量和 `tentative/confirmed` 可视化，但不应为了演示数量而隐藏真实观测。
- 导航时的目标选择属于后续任务层，不在当前建图流程中做 Top-K 或实验区过滤。

## License

Apache-2.0，见 [LICENSE](LICENSE)。模型权重、Ultralytics 及其他依赖仍分别遵循各自许可证。
