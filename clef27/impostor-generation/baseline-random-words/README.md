# Random-Words Baseline for PAN'27 Impostor Generation

`RandomWordsImpostorGenerator` samples English words from an empirical unigram distribution
([wordfreq](https://pypi.org/project/wordfreq/)) and formats them as pseudo-sentences. Each impostor is as long as the
input text. The impostors have plausible word frequencies but no syntax, topic or style, so this is a lower bound.

## Run it locally

```
pip install -e ../impostors-method -e .
../run-local.sh RandomWordsImpostorGenerator
```

## Submit to TIRA (TODO)

```
tira-cli code-submission --dry-run \
    --path . \
    --task impostor-generation-panclef-2027 \
    --dataset spot-check-dataset-20270101-training \
    --command 'impostor-cli run RandomWordsImpostorGenerator $inputDataset $outputDir'
```
