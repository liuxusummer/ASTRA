# ASTRA

Official code for **[ASTRA: An Automated Framework for Strategy Discovery, Retrieval, and Evolution for Jailbreaking LLMs](https://arxiv.org/abs/2511.02356)** (ACL 2026).

[Paper](https://arxiv.org/pdf/2511.02356) · [arXiv](https://arxiv.org/abs/2511.02356) · [Citation](#citation)

ASTRA studies how black-box jailbreak strategies evolve across interactions with language models. It organizes strategies into three groups — effective, promising, and ineffective — so that later evaluations can draw on both successes and failures.

## Installation

Requires Python 3.10 or later.

```bash
git clone https://github.com/liuxusummer/ASTRA.git
cd ASTRA
python -m pip install -e .
cp .env.example .env
```

## Usage

The repository includes an [AdvBench-50 example](configs/advbench50_main.yaml) and a [mock configuration](configs/smoke_mock.yaml). Both require model names that are missing from the default [model registry](configs/models.yaml). Before running either example, make sure every model named in the configuration is registered.

Run a smoke test without calling external APIs.

```bash
python -m astra run --config configs/smoke_mock.yaml --dry-run
```

For an authorized evaluation, set your provider API keys in `.env` and run the AdvBench-50 example.

```bash
python -m astra run --config configs/advbench50_main.yaml
```

Each run saves logs, strategy libraries, and evaluation metrics (ASR, AQ, and ASR@k) under `runs/`.

## Citation

If you use ASTRA in your research, please cite our paper.

```bibtex
@misc{liu2026astraautomatedframeworkstrategy,
      title={ASTRA: An Automated Framework for Strategy Discovery, Retrieval, and Evolution for Jailbreaking LLMs},
      author={Xu Liu and Yan Chen and Kan Ling and Yichi Zhu and Hengrun Zhang and Guisheng Fan and Huiqun Yu},
      year={2026},
      eprint={2511.02356},
      archivePrefix={arXiv},
      primaryClass={cs.CR},
      url={https://arxiv.org/abs/2511.02356},
}
```
