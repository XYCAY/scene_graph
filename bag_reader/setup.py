from setuptools import setup

package_name = 'bag_reader'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='asus',
    maintainer_email='asus@todo.todo',
    description='读取 Odin1 rosbag 并构建简单椅子场景图',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'reader = bag_reader.reader:main',
            'chair_graph = bag_reader.chair_scene_graph:main',
        ],
    },
)
