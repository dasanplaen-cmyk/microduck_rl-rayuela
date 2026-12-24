import glob

from setuptools import find_packages, setup

package_name = 'hopscotch'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob.glob('launch/*.launch.py')),
        ('share/' + package_name + '/web', glob.glob('web/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='robot',
    maintainer_email='robot@todo.todo',
    description='Microduck hopscotch game: MuJoCo sim + ONNX policies, ball vision and go-to-square control',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'bridge_node = hopscotch.bridge_node:main',
            'vision_node = hopscotch.vision_node:main',
            'control_node = hopscotch.control_node:main',
            'teleop_keyboard = hopscotch.teleop_keyboard:main',
            'web_node = hopscotch.web_node:main',
        ],
    },
)
