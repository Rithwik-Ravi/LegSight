from glob import glob

from setuptools import find_packages, setup

name = "legged_perception"
setup(
    name=name,
    version="0.1.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{name}"]),
        (f"share/{name}", ["package.xml"]),
        (f"share/{name}/launch", glob("launch/*.py")),
        (f"share/{name}/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Rithwik Ravi Kumar",
    maintainer_email="147624938+Rithwik-Ravi@users.noreply.github.com",
    description="Legged robot perception",
    license="AGPL-3.0-only",
    entry_points={"console_scripts": [
        f"obstacle_stop = {name}.nodes.obstacle_stop_node:main",
        f"terrain_seg = {name}.nodes.terrain_seg_node:main",
        f"terrain_fusion = {name}.nodes.terrain_fusion_node:main",
        f"perception_health = {name}.nodes.health_node:main",
    ]},
)
