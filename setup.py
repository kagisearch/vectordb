#pylint: disable = line-too-long, trailing-whitespace, trailing-newlines, line-too-long, missing-module-docstring, import-error, too-few-public-methods, too-many-instance-attributes, too-many-locals

from pathlib import Path

from setuptools import setup, find_packages

setup(
    name="vectordb2",
    version="0.2.1",
    packages=find_packages(),
    install_requires=[
        "torch>=1.9.0",
        "transformers>=4.10.0",
        "numpy>=1.21.0",
        "scikit-learn>=0.24.0",
        "scipy>=1.7.0",
        "sentence_transformers",
        "faiss-cpu",
    ],
    extras_require={
        # Only needed for the "fast" and "multilingual" embeddings.
        "tensorflow": [
            "tensorflow-text",
            "tensorflow-hub",
            "numpy<2.6",  # tensorflow 2.22.1 fails to import with numpy 2.6
            "setuptools<81",  # tensorflow-hub 0.16.1 imports pkg_resources
        ],
    },
    author="Vladimir Prelovac",
    author_email="vlad@kagi.com",
    description="A lightweight Python package for storing and retrieving text using chunking, embedding, and vector search",
    long_description=(Path(__file__).parent / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    keywords="text chunking embedding vector search",
    url="https://github.com/kagisearch/vectordb",
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.6",
        "Programming Language :: Python :: 3.7",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
)
