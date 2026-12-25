# Reviewing book-field labels by hand

A local worksheet shows 32 fixed training records from the October baseline, so that a
person can check publisher labels against the title and description. Nobody has filled one
in, and the merge study does not need it: it treats publisher labels as complete.

```sh
python scripts/research.py review build --help   # writes the worksheet page
python scripts/research.py review import --help  # checks an exported draft
```

An imported draft stays a candidate. A decision that contradicts a source label is
refused, so keep the exported draft. The code that settled such conflicts and exported
training data was never used and was removed in December 2026; Git history keeps it.
