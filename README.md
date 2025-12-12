# LMs HW2

## Setup

```python

uv venv
uv pip install transformers datasets pandas numpy torch mteb streamlit sentence_transformers

source .venv/bin/activate

# No need to run these two if models are already present
python prepare_topic_pairs.py
python finetune_embeddings.py

# to regenerate outputs/comparison_* 
python evaluate_mteb.py

# otherwise just run this
python -m streamlit run ui/app.py

```