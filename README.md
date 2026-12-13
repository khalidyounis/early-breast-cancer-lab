# Early Breast Cancer Lab

**Goal: find breast cancer earlier.** This project works on AI that reads a routine screening mammogram
which still looks normal and estimates a woman's risk of developing breast cancer in the years ahead, so
that higher-risk women can be followed more closely and cancers caught sooner.

Early-prediction research has a hard problem of its own: cancers are few, the same data gets looked at
many times, and a model can appear to improve by luck or by reading the scanner instead of the breast.
This repository is the open part of the project: the evaluation toolkit that guards against exactly that.
It works with any table of model scores, in breast screening or any other screening setting.

**What is here, and what is not.** Here: four small command-line tools, tests, and made-up demo data.
Not here: the models, trained weights and patient data of the research project, which are not published.

## The tools

| Tool | Question it answers |
|---|---|
| `evallab.power` | Before I run this comparison: can it prove anything with the cases I have? |
| `evallab.bench` | Does my new score beat the baseline, and how many times have I already looked? |
| `evallab.shortcut` | Is my score winning for the right reason, or reading the site, the machine or the year? |
| `evallab.ledger` | Has this idea, or something like it, been tried before, and what did it teach? |

### power: can the test prove anything?

```
python -m evallab.power auc --cases 283 --gain 0.02 --spread 0.15 --gate 0.02
```

Reports the standard error, the chance that a true gain of that size ends up with a 95% interval above
zero, the chance of reaching a point-estimate gate, the chance of reaching the gate by luck alone, and how
many cases would be needed for an 80% chance.

### bench: one counted look at a time

```
python examples/make_demo.py
python -m evallab.bench --table demo_exams.csv --name "good idea" --score-col good_idea \
    --baseline baseline --strata site year --predict "a gain of about +0.05"
python -m evallab.bench --looks
```

- People are split into an explore half and a confirm half by a fixed hash of the person identifier.
- Every look is written to a log, together with the prediction you must give before the look.
- The confirm half can be used once per idea name. A second attempt is refused.
- With `--strata`, a case exam is compared only with control exams of the same stratum.
- Intervals come from paired draws of whole people.
- Alongside AUC it prints sensitivity, specificity, precision, NPV, accuracy, F1, Cohen's kappa and MCC at
  90% specificity.

### shortcut: is the score reading the machine?

```
python -m evallab.shortcut demo_exams.csv --outcome case --score shortcut_idea --nuisance site
```

Reports how well the nuisance columns alone separate cases from controls, and what is left of the score
when cases are compared only with controls from the same group.

### ledger: everything tried, including what failed

```
python -m evallab.ledger --file ledger.json add
python -m evallab.ledger --file ledger.json search texture density
```

A plain JSON file with one entry per idea: what was tried, on what data, the verdict, the numbers and the
lesson.

## Install and test

```
pip install -e .[test]
pytest
```

Needs Python 3.9 or later, numpy and pandas.

## Not a medical device

These are research tools for evaluating model scores. They do not read images and must not be used to make
decisions about patients.

## Licence

GNU Affero General Public License v3.0 or later. See `LICENSE`.
