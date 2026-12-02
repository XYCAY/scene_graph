"""第一课：rosbag 消费者——订阅 Odin1 图像与点云。

这是场景图 pipeline 的第 0 块砖：
    回放 bag 时，本节点订阅 /odin1/image/compressed 和 /odin1/cloud_slam，
    把每 30 帧的图像存成 jpg，并打印点云的字段结构。
后续的第①步（检测分割）就是在 img_cb 里换上一台检测模型。
"""
from pathlib import Path

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, PointCloud2


class BagReader(Node):
    def __init__(self):
        super().__init__('bag_reader')
        self.out_dir = Path.home() / 'bag_out'
        self.out_dir.mkdir(exist_ok=True)
        self.count = 0
        self.create_subscription(
            CompressedImage, '/odin1/image/compressed', self.img_cb, 10)
        self.create_subscription(
            PointCloud2, '/odin1/cloud_slam', self.cloud_cb, 10)
        self.get_logger().info('bag_reader 已启动，等待 bag 回放数据……')

    def img_cb(self, msg: CompressedImage):
        # CompressedImage.data 本身就是 JPEG 字节，直接写盘即是 .jpg
        if self.count % 30 == 0:
            p = self.out_dir / f'frame_{self.count:05d}.jpg'
            p.write_bytes(bytes(msg.data))
            self.get_logger().info(f'已保存图像 {p.name}')
        self.count += 1

    def cloud_cb(self, msg: PointCloud2):
        if self.count % 100 == 1:
            fields = [f.name for f in msg.fields]
            self.get_logger().info(
                f'点云一帧: {msg.width} 点, 字段 {fields}')


def main():
    rclpy.init()
    rclpy.spin(BagReader())
    rclpy.shutdown()
