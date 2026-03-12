from setuptools import setup, find_packages

setup(
    name="llm-evaluation-framework",
    version="0.1.0",
    description="Systematic framework for evaluating LLM systems",
    author="Your Name",
    author_email="your.email@example.com",
    packages=find_packages(),
    install_requires=[
        "click>=8.1.7",
        "pydantic>=2.5.0",
        "python-dotenv>=1.0.0",
        "pyyaml>=6.0",
        "openai>=1.3.0",
        "anthropic>=0.7.0",
        "requests>=2.31.0",
        "sentence-transformers>=2.2.2",
        "scikit-learn>=1.3.2",
        "numpy>=1.24.3",
        "rouge-score>=0.1.2",
        "nltk>=3.8.1",
        "plotly>=5.17.0",
        "jinja2>=3.1.2",
        "aiohttp>=3.9.1",
        "tqdm>=4.66.1",
        "tiktoken>=0.5.1",
    ],
    entry_points={
        "console_scripts": [
            "llm-eval=src.cli:main",
        ],
    },
)