import os
from glob import glob

from setuptools import setup

package_name = "vision_depth"

setup(
    name=package_name,
    version="0.0.1",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
        (os.path.join("share", package_name, "config"), glob("config/*.xml")),
        (os.path.join("share", package_name, "config"), glob("config/*.rviz")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="up70",
    maintainer_email="up70@example.com",
    description="Orbbec Gemini 336L 俯视机械臂视觉触发识别与话题发布",
    license="Proprietary",
    entry_points={
        "console_scripts": [
            "rgbd_arm_node = vision_depth.rgbd_arm_node:main",
        ],
    },
)
