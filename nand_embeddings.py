"""chars2vec (author name) and SPECTER2 (title + abstract) embeddings for the NAND model.
The NAND model (nand_model.py) expects each mention as a single 818-dim vector:
chars2vec(author_name) + SPECTER2(title + abstract) [768-dim].
Update device to gpu if available
"""
import numpy as np
import torch
from tqdm.auto import tqdm
from adapters import AutoAdapterModel  # deferred: heavy/optional dep
from transformers import AutoTokenizer
import chars2vec

CHARS2VEC_MODEL = 'eng_50'  # 50-dim, matches the NAND model's 50 + 768 = 818 input
SPECTER2_MODEL = 'allenai/specter2_base'
SPECTER2_ADAPTER = 'allenai/specter2'
SPECTER2_MAX_LENGTH = 512


def load_chars2vec_model():
    return chars2vec.load_model(CHARS2VEC_MODEL)


def embed_author_names(chars2vec_model, author_names):
    """author_names: list of str, e.g. 'Smith, John A.' -> (n, 50) array."""
    return chars2vec_model.vectorize_words(list(author_names))


def load_specter2_model(device='cpu'):

    tokenizer = AutoTokenizer.from_pretrained(SPECTER2_MODEL)
    model = AutoAdapterModel.from_pretrained(SPECTER2_MODEL)
    model.load_adapter(SPECTER2_ADAPTER, source='hf', load_as='specter2', set_active=True)
    model.to(device)
    model.eval()
    return tokenizer, model


def embed_papers(tokenizer, model, titles, abstracts, device='cpu', batch_size=32):
    """titles, abstracts: list of str, same length -> (n, 768) array.

    SPECTER2 expects title + [SEP] + abstract as the input text.
    """

    texts = [title + tokenizer.sep_token + abstract for title, abstract in zip(titles, abstracts)]

    embeddings = []
    batch_starts = range(0, len(texts), batch_size)
    with torch.no_grad():
        for start in tqdm(batch_starts, desc='SPECTER2 embedding', total=len(batch_starts)):
            batch = texts[start:start + batch_size]
            inputs = tokenizer(
                batch, padding=True, truncation=True, max_length=SPECTER2_MAX_LENGTH, return_tensors='pt'
            ).to(device)
            output = model(**inputs)
            cls_embeddings = output.last_hidden_state[:, 0, :]
            embeddings.append(cls_embeddings.cpu().numpy())

    return np.concatenate(embeddings, axis=0)


