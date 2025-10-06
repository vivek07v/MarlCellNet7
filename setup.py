#!/usr/bin/env python3
"""
MARLCellNet: Multi-Agent Reinforcement Learning for Massive MIMO Power Control
"""

from setuptools import setup, find_packages
import os

# Read the README file
def read_readme():
    with open("README.md", "r", encoding="utf-8") as fh:
        return fh.read()

# Read requirements
def read_requirements():
    with open("requirements.txt", "r", encoding="utf-8") as fh:
        return [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="marlcellnet",
    version="1.0.0",
    author="Vivek Vignesh",
    author_email="vivek.vignesh@example.com",
    description="Multi-Agent Reinforcement Learning for Massive MIMO Power Control",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    url="https://github.com/vivekvignesh/MARLCellNet",
    project_urls={
        "Bug Reports": "https://github.com/vivekvignesh/MARLCellNet/issues",
        "Source": "https://github.com/vivekvignesh/MARLCellNet",
        "Documentation": "https://github.com/vivekvignesh/MARLCellNet#readme",
    },
    packages=find_packages(),
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Science/Research",
        "Intended Audience :: Developers",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Information Analysis",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Operating System :: OS Independent",
        "Framework :: Jupyter",
    ],
    python_requires=">=3.8",
    install_requires=read_requirements(),
    extras_require={
        "dev": [
            "pytest>=7.2.0",
            "pytest-cov>=4.0.0",
            "black>=22.12.0",
            "flake8>=6.0.0",
            "mypy>=1.0.0",
            "pre-commit>=3.0.0",
            "isort>=5.12.0",
            "bandit>=1.7.0",
        ],
        "docs": [
            "sphinx>=5.3.0",
            "sphinx-rtd-theme>=1.2.0",
        ],
        "gpu": [
            "torch==2.0.0+cu118",
            "torchaudio==2.0.1+cu118",
            "torchvision==0.15.1+cu118",
        ],
    },
    entry_points={
        "console_scripts": [
            "marlcellnet-train=marlcellnet.cli:train",
            "marlcellnet-eval=marlcellnet.cli:evaluate",
            "marlcellnet-viz=marlcellnet.cli:visualize",
        ],
    },
    include_package_data=True,
    package_data={
        "marlcellnet": [
            "visualizations/*.html",
            "visualizations/*.png",
            "configs/*.yaml",
            "configs/*.json",
        ],
    },
    keywords=[
        "reinforcement-learning",
        "multi-agent",
        "marl",
        "massive-mimo",
        "power-control",
        "wireless-networks",
        "5g",
        "6g",
        "ray-rllib",
        "pettingzoo",
        "pytorch",
        "machine-learning",
        "deep-learning",
    ],
    zip_safe=False,
)
