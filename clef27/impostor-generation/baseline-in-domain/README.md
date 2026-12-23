# In-domain Impostor Baseline (Koppel & Winter, 2014) for PAN'27 Impostor Generation

`InDomainImpostorGenerator` uses **other texts of an in-domain collection** as impostors, here the dataset itself
(`IMPOSTOR_COLLECTION`). For every text, the 1.5 × _n_ most similar other texts (space-free character 4-gram TF-IDF,
min-max similarity) are the potential impostors, of which _n_ are drawn at random
([Koppel & Winter, 2014](https://asistdl.onlinelibrary.wiley.com/doi/pdf/10.1002/asi.22954);
[Gutekunst et al., 2026](https://aclanthology.org/2026.findings-emnlp.164/)). The collection must have more than _n_ texts.

Approaches get neither topics nor authors, so the pool is the whole collection. Texts by the *same* author can therefore
become impostors and make same-author pairs look like different-author pairs.

## Run it locally

```
pip install -e ../impostors-method -e .
IMPOSTOR_COLLECTION=../spot-check-dataset ../run-local.sh InDomainImpostorGenerator
```

## Submit to TIRA (TODO)

```
tira-cli code-submission --dry-run \
    --path . \
    --task impostor-generation-panclef-2027 \
    --dataset spot-check-dataset-20270101-training \
    --command 'IMPOSTOR_COLLECTION=$inputDataset impostor-cli run InDomainImpostorGenerator $inputDataset $outputDir'
```

## References

- [Koppel, M., & Winter, Y. (2014)](https://asistdl.onlinelibrary.wiley.com/doi/pdf/10.1002/asi.22954). Determining if two documents are written by the same author. JASIST 65(1), 178–187.
- [Gutekunst, K. M., et al. (2026)](https://aclanthology.org/2026.findings-emnlp.164/). The Impostors Method as a Statistical Test for Authorship Verification With Large Language Models as Sampling Source for Hard Negatives. EMNLP 2026.
