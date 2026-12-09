"""Load the three neural models used by Retrieve-then-Disambiguate."""

from dataclasses import dataclass

from . import nand_embeddings, nand_model


@dataclass
class Models:
    chars2vec: object
    specter_tokenizer: object
    specter: object
    nand: object


def load_models(device='cpu', checkpoint=None):
    checkpoint = checkpoint or nand_model.CHECKPOINT_PATH
    tokenizer, specter = nand_embeddings.load_specter2_model(device)
    return Models(
        chars2vec=nand_embeddings.load_chars2vec_model(),
        specter_tokenizer=tokenizer,
        specter=specter,
        nand=nand_model.load_nand_model(str(checkpoint), device),
    )
