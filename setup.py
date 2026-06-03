from setuptools import setup, find_packages

setup(
    name="cellrefine",
    version="1.0.0",
    author="Sachini Weerasekara",
    description=(
        "CellRefine: a post-pretraining framework for single-cell foundation models "
        "that integrates marker-gene contrastive alignment and structured latent "
        "representations to improve cell identity annotation, gene imputation, and "
        "perturbation response prediction."
    ),
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/sachininw/CellRefine",
    packages=find_packages(),
    package_data={
        "tokenizer": ["*.pkl"],
    },
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.1.0",
        "accelerate>=0.26.0",
        "deepspeed>=0.13.0",
        "transformers>=4.38.0",
        "datasets>=2.17.0",
        "huggingface_hub>=0.22.0",
        "peft>=0.8.0",
        "safetensors>=0.4.0",
        "numpy>=1.24.0",
        "scipy>=1.12.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.4.0",
        "anndata>=0.10.0",
        "loompy>=3.0.6",
        "tqdm>=4.66.0",
        "tensorboard>=2.15.0",
        "packaging>=23.0",
    ],
)
