from pathlib import Path
from setuptools import find_packages, setup

ROOT = Path(__file__).parent
README = (ROOT / "README.md").read_text(encoding="utf-8")

setup(
    name="breast-cancer-detection",
    version="1.0.0",
    author="Rajat Kumar Majumdar",
    author_email="rdmajumdar007@gmail.com",
    description="Breast Cancer H&E to IHC (HER2) Virtual Staining Pipeline",
    long_description=README,
    long_description_content_type="text/markdown",
    url="https://github.com/rajat-create/Breast-Cancer-Detection",
    license="MIT",
    package_dir={"": "PyramidPix2pix"},
    packages=find_packages(where="PyramidPix2pix"),
    python_requires=">=3.8",
    install_requires=[
        "torch>=1.4.0",
        "torchvision>=0.5.0",
        "numpy",
        "pillow",
        "dominate>=2.4.0",
        "visdom>=0.1.8.8",
        "kornia",
        "opencv-contrib-python",
        "scikit-image",
        "tqdm",
        "scipy",
        "lpips",
    ],
)
