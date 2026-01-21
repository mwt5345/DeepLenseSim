from setuptools import setup

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="DeepLenseSim",
    version="0.1",
    description="Simulations for DeepLense Project",
    license="MIT",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Michael W. Toomey",
    author_email="michael_toomey@brown.edu",
    packages=["deeplense"],
    python_requires=">=3.10,<3.13",
    install_requires=[
        "numpy<2",
        "scipy",
        "matplotlib",
        "colossus",
        "lenstronomy>=1.11.0",  # ensures pseudo_double_powerlaw exists
        "astropy<6",
        "mcfit",
    ],
)
