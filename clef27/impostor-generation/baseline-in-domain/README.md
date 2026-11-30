# In-domain Impostor Baseline (Koppel & Winter, 2014) for PAN'27 Impostor Generation

Impostors are **other texts of the same dataset** (passed to the generator's `fit`). For every text, the 1.5 × _n_ most similar other texts
(space-free character 4-gram TF-IDF, min-max similarity) are the potential impostors, of which _n_ are drawn
at random ([Koppel & Winter, 2014](https://asistdl.onlinelibrary.wiley.com/doi/pdf/10.1002/asi.22954)).

No external data is needed, but the dataset must be large enough (more than _n_ texts). 
[Koppel & Winter (2014)](https://asistdl.onlinelibrary.wiley.com/doi/pdf/10.1002/asi.22954) also retrieved impostors on the fly via web search; that is not possible on TIRA because submissions run
without internet access.

The Impostors Method drops impostors that are near-copies of the pair's texts. 
In this basic set-up, other texts by the *same* author can become impostors and make same-author pairs look like different-author pairs.

## Run it locally

```
pip install -e ../impostors-method
pip install scikit-learn
../run-local.sh .
```

## Submit to TIRA (TODO)

```
tira-cli code-submission --dry-run \
    --path . \
    --task impostor-generation-panclef-2027 \
    --dataset spot-check-dataset-20270101-training \
    --command 'impostors-method run --generator /generator.py --input $inputDataset --output-directory $outputDir --jobs 0'
```

See `../baseline-random-words/README.md` for details on the format and the submission.

Reference: [Koppel, M., & Winter, Y. (2014)](https://asistdl.onlinelibrary.wiley.com/doi/pdf/10.1002/asi.22954). Determining if two documents are written by the same author.
JASIST 65(1), 178–187.
