# MLinspector

Cross-checks ML models against a dataset and recommends the best fit, plus a dataset profiling/report module.

## Install

```bash
pip install MLinspector
```

## Usage

```python
from mlinspector import MLinspector

scout = MLinspector()
scout.analyze(df, target="my_target_column")
scout.recommend(df, target="my_target_column")
```# MLinspector
