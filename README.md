# Odin1 移动机器人多类别三维场景图构建（v0.2）

基于 ROS 2 Humble 和留形科技 Odin1 rosbag 的轻量、可解释三维场景图自动构建与查询工具。支持多类别实例分割、FishPoly 点云投影、多视角体素融合、空间关系推理及语义导航目标点解算。

> v0.1 仅椅子构建脚本仍以 `chair_graph` 命令保留，用于对照回归。

## 处理流程

```text
离线读取 rosbag（图像 + cloud_slam + 高低频 odometry + TF）
→ YOLO11s-seg（椅子）+ YOLOE-11s-seg（开放词汇文本提示 + 负样本竞争）
→ 多帧点云累积 + FishPoly 投影 + 窗口遮挡判断 + 掩码腐蚀
→ 距离自适应 3D DBSCAN 最大簇 + 尺寸/落地先验 + HSV 主色
→ 跨帧匈牙利全局匹配（点云重叠率 + 中心距离）+ 体素融合
→ 后处理同类合并与跨类子集抑制
→ 几何空间关系（near / on / left_of / right_of）
→ JSON / JSONL / PLY / 俯视 PNG / 实例拼图 / RViz Markers / 中文报告
```

### 坐标系与关系约定

- **全局坐标系**：当前 Odin1 bag 统一使用 `odom`（右手系，`+Z` 竖直向上）。程序用覆盖完整 bag 的高低频 odometry 构造 `odom → imu`，并由首条直接相机 TF 求解固定外参 `imu → camera_0`。
- **视角无关关系**：
  - `near`（无向）：两物体融合点云的 XY 表面最小距离 $\le 0.55\text{ m}$。
  - `on`（有向，`A on B`）：支撑面 $B \in \{\text{table, cabinet, shelf}\}$，被支撑物底部高度与支撑面顶部垂向间隙 $\le 0.18\text{ m}$ 且水平支撑重叠 $\ge 0.45$。
- **观察者视线方向关系（`observer_los`）**：
  - `left_of` / `right_of`（有向）：以观察者位置 $\mathbf{p}_{\text{obs}}$（默认取录制起始相机位置，查询时可指定任意机器人坐标）指向参照物 $B$ 的水平视线 $\hat{\mathbf{f}}$ 为前向，$\hat{\mathbf{u}}=(0,0,1)$ 为上向，$\hat{\mathbf{l}}=\hat{\mathbf{u}}\times\hat{\mathbf{f}}$ 为左向，根据目标物 $A$ 相对 $B$ 的横向投影判定，并在每条边与 `conventions.direction_reference` 中显式记录参照系与观察者坐标。

## 输入要求

| 话题 | 类型 | 用途 |
| --- | --- | --- |
| `/odin1/image/compressed` | `sensor_msgs/msg/CompressedImage` | JPEG 彩色图 |
| `/odin1/cloud_slam` | `sensor_msgs/msg/PointCloud2` | `odom` 下的三维点云 |
| `/odin1/odometry` | `nav_msgs/msg/Odometry` | 低频机体位姿 |
| `/odin1/odometry_highfreq` | `nav_msgs/msg/Odometry` | 高频机体位姿 |
| `/tf` | `tf2_msgs/msg/TFMessage` | 相机外参及其他变换 |

标定文件采用 Odin1 驱动的 `cam_0: FishPoly` YAML 格式（默认自动查找 `~/.ros/odin_ros_driver/calib.yaml`）。

## 环境与构建

依赖：Ubuntu 22.04、ROS 2 Humble、Python 3.10、OpenCV、NumPy、SciPy、Open3D、PyYAML、Ultralytics，以及权重 `~/yolo11s-seg.pt` 与 `~/weights/yoloe-11s-seg.pt`（首次运行开放词汇提示时自动缓存提示词权重至 `~/weights/prompt_cache/`）。

```bash
cd ~/sg_ws
python3 -m pip install -r src/scene_graph/requirements.txt
colcon build --packages-select bag_reader
source install/setup.bash
```

## 运行命令

### 1. 单场景自动建图（`scene_graph`）

```bash
ros2 run bag_reader scene_graph ~/bags/20261127_demo_layout_a
```

常用参数：`--output`、`--calibration`、`--config`（覆盖 `default_config.yaml`）、`--set key.sub=val`、`--stride`、`--start`、`--end`、`--debug`。

### 2. 多场景批量建图（`batch_graph`）

```bash
ros2 run bag_reader batch_graph --root ~/bags
```

自动扫描有效 Odin1 bag 目录（默认跳过 `*_dropouts`），复用单份检测模型顺序构建并生成 `scene_graph_batch/batch_summary.md`。

### 3. 关系查询与语义导航目标点解算（`query_graph`）

```bash
# 查询“桌子旁边的椅子”排序
ros2 run bag_reader query_graph ~/bags/20261127_demo_layout_a/scene_graph_v2 \
  --target chair --near-class table

# 解算“走到黑色椅子右侧 1.0 米”的目标位姿
ros2 run bag_reader query_graph ~/bags/20261127_demo_layout_a/scene_graph_v2 \
  --target chair --color black --nav-side right --distance 1.0
```

### 4. 旧版单类椅子回归入口（`chair_graph`）

```bash
ros2 run bag_reader chair_graph ~/bags/20261127_demo_layout_a/bag \
  --calibration ~/.ros/odin_ros_driver/calib.yaml \
  --output ~/bags/20261127_demo_layout_a/chair_graph
```

## 输出目录结构

```text
OUTPUT_DIR/
├── scene_graph.json       # 属性图主文件（conventions / summary / objects / edges）
├── observations.jsonl     # 全部三维观测与关联候选记录
├── scene_graph.png        # 带点云底图、轨迹、旋转 OBB 与关系边的俯视图
├── gallery.jpg            # 全部确认物体的缩略图拼图（便于人工核查）
├── crops/                 # 各实例代表帧裁剪图
├── clouds/                # 各实例及场景融合点云（.ply）
├── markers.json           # RViz MarkerArray 描述清单
├── report.md              # 中文质量诊断与查询校验报告
└── calib.yaml             # 本次标定副本
```

## 示例结果

- `examples/demo_layout_a/`：v0.1 椅子基线示例（7 个椅子节点、2 条 `near` 边）。
- `examples/demo_layout_a_v2/`：v0.2 多类别示例（25 个确认物体：chair/table/cabinet/monitor/trash_bin/shelf/whiteboard，165 条关系；“桌子旁边的椅子”自动命中推入桌下的近位椅 `chair_02`，点云表面间距 `0.000 m`）。

## License

Apache-2.0，见 [LICENSE](LICENSE)。模型权重、Ultralytics 及其他依赖分别遵循各自许可证。
