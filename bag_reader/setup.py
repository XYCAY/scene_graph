from setuptools import setup

package_name = 'bag_reader'

setup(
    name=package_name,
    version='0.2.0',
    packages=[package_name, package_name + '.sg'],
    package_data={
        package_name + '.sg': ['default_config.yaml'],
    },
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='asus',
    maintainer_email='asus@todo.todo',
    description='Odin1 rosbag 多类别三维场景图自动构建与语义查询工具',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'reader = bag_reader.reader:main',
            'chair_graph = bag_reader.chair_scene_graph:main',
            'scene_graph = bag_reader.sg.cli:build_main',
            'batch_graph = bag_reader.sg.cli:batch_main',
            'query_graph = bag_reader.sg.cli:query_main',
        ],
    },
)
