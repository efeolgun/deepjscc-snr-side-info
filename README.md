# SNR Side Information in Deep JSCC: Gain Versus Estimation Loss

This repository holds the code, results and report of a course project by Efe Olgun. The project studies a deep joint source-channel coding network (DeepJSCC) with attention modules, called ADJSCC. The network takes the channel signal-to-noise ratio (SNR) as an input. A real receiver can only estimate the SNR, for example from pilot symbols. The question is when the gain of the SNR input is larger than the loss caused by an estimated SNR. The main results, copied from the abstract of the report:

> I compare my model `adj` with one trained the same way whose SNR input is always 10 dB. Their difference in image quality (PSNR) is the gain $G$. The loss $L$ is what `adj` loses with a wrong SNR, from a fixed offset or $N$ pilots. The bandwidth ratio $k$/$n$ does not count the pilots. Clear means that three seeds agree in sign and the size of their mean exceeds their range. At $k$/$n$ = 1/12 with additive white Gaussian noise (AWGN), $G$ is clear but small: 0.07 to 0.20 dB at SNRs of 0 to 20 dB. With one or two pilots, $L$ clearly exceeds $G$ at low SNR; from two up, $G$ clearly exceeds $L$ at high SNR. At $k$/$n$ = 1/6, $G$ is never clear and $G$ minus $L$ never clearly positive. $G$ and the mean $L$ of `adj` are both at most 0.77 dB on AWGN at SNRs of 0 to 20 dB. So `adj` depends little on its SNR input. On AWGN, a wrong SNR at the encoder and decoder also costs it less than a digital JPEG2000 link in every test.

## Report

The report is `report/report.pdf`. Its source is `report/report.tex`.

## Folders

- `jscc/`: the model, channel, data loading, metrics, JPEG2000 baseline and experiment list.
- `scripts/`: command line programs for training, evaluation, figures, numbers and the report build.
- `tests/`: the test suite, started with `tests/run_tests.py`.
- `checks/`: checks of results, figures, numbers, citations and writing style, with their allowlists.
- `runs/`: one folder per trained model, with its arguments, training log and finish record.
- `results/`: evaluation tables as CSV files, in one folder per evaluation, and `claims.json`.
- `figures/`: the figures of the report as PDF and PNG, and `MANIFEST.tsv`.
- `report/`: the LaTeX source, generated number files, bibliography style and the PDF.
- `literature/`: the bibliography `refs.bib` and the table of numbers quoted from other papers.
- `generated/`: number files that `scripts/claims.py` writes.
- `docs/`: the project proposal and the design notes.
- `requirements-lock.txt`: the Python packages that were used.

## How to reproduce

### Setup

Install the packages with `pip install -r requirements-lock.txt`. They were used with Python 3.12. The code runs on an Apple GPU (MPS) when one is available, and on the CPU otherwise. It does not select a CUDA GPU.

The data is not shipped, and the code does not download it:

- CIFAR-10, Python version: unpack `cifar-10-python.tar.gz` into `data/`, so that `data/cifar-10-batches-py/` holds `data_batch_1` to `data_batch_5`, `test_batch` and `batches.meta`. The code reads it with `torchvision.datasets.CIFAR10(root="data", download=False)`, which checks the files.
- Kodak: the 24 Kodak photos as PNG files in `data/kodak/` (for example `kodim01.png` to `kodim24.png`). Only the suite V45 uses them. Its LPIPS metric loads AlexNet weights through torchvision, which downloads them on first use.

### What is shipped

`runs/` holds the arguments, the training log and the finish record (`done.json`) of each of the 64 models. The model weights (`model.pt`) are not shipped. This has three effects:

- `python scripts/run_queue.py` skips every run that has a `done.json`, so on the shipped `runs/` it trains nothing.
- `python scripts/evaluate.py V1` keeps every existing CSV file in `results/`. With `--replace` it stops, because `model.pt` is missing.
- `python scripts/baseline_jpeg2000.py analyze` stops, because `results/V7.csv` and `results/V8.csv` exist. With `--replace` it moves them to `results/archive/<time>/` and writes new ones.

Training, evaluation and the baseline record the git commit of the code. They refuse to run while tracked files have uncommitted changes. The option `--allow_dirty` lifts this, but only with an output folder other than `runs/` or `results/`. `baseline_jpeg2000.py encode` always writes `results/cache/`, so it cannot use the option.

### Train and evaluate again

Write new runs and results to other folders, for example under `smoke/`, which git ignores. Train all 64 models, three at a time:

    python scripts/run_queue.py --workers 3 --runs_dir smoke/runs --logs_dir smoke/logs

Or train one model, for example the ADJSCC model on AWGN with c = 8 and seed 0:

    python scripts/train.py --channel awgn --c 8 --kind adj --seed 0 --out smoke/runs

In the shipped logs, the epochs of one run took 0.3 to 0.9 hours in total on an Apple GPU.

Evaluate each suite. The suites are V1, V2, V3, V45 and V6:

    python scripts/evaluate.py V1 --runs_dir smoke/runs --out smoke/results

Compute the JPEG2000 baseline. `encode` writes `results/cache/`, which git ignores. `analyze` writes `V7.csv` and `V8.csv`:

    python scripts/baseline_jpeg2000.py encode
    python scripts/baseline_jpeg2000.py analyze --out smoke/results

In a test on a Mac, `encode` took 13 minutes with its default 6 worker processes. The new `V7.csv` and `V8.csv` matched the shipped files in every column except `git_commit`.

Then make the numbers and figures from the new results. Both outputs carry a SMOKE mark, because they do not come from the main `results/`:

    python scripts/claims.py --results smoke/results --out smoke/claims
    python scripts/figures.py --results smoke/results --out smoke/figures

`claims.py` reads the training logs from the runs folder beside the results folder, here `smoke/runs/`.

### Numbers and figures from the shipped results

These commands rewrite `results/claims.json`, `report/numbers.tex`, `report/litnumbers.tex`, `generated/` and `report/design.tex`. On the shipped results the files do not change:

    python scripts/claims.py
    python scripts/design_numbers.py

`python scripts/figures.py` without options stops in this repository. It first runs `checks/check_results.py --final`, and that check looks up the commits of the private development repository. Two other ways work. `python scripts/figures.py --draft` redraws `figures/` and `figures/MANIFEST.tsv`, and marks each figure DRAFT. To keep the shipped figures, copy the results and draw into another folder:

    mkdir -p smoke
    cp -R results smoke/results_copy
    python scripts/figures.py --results smoke/results_copy --out smoke/figures

## Build the report and check the numbers

One command builds the report from the shipped results:

    python scripts/build_release.py

It needs Python with the packages of `requirements-lock.txt`, `tectonic` with its cached packages, and `swift` on macOS to read the PDF text. It runs these steps. If a check fails, it stops before the compile step, and it copies the PDF only when every step passes:

1. `scripts/claims.py` regenerates `results/claims.json`, `report/numbers.tex`, `report/litnumbers.tex` and `generated/` from `results/`. The build fails if one of them differs from the shipped file.
2. `scripts/design_numbers.py --check` confirms that `report/design.tex` matches the code.
3. `checks/check_results.py --final` and `checks/check_figures.py --final` check the result tables and the figures.
4. `checks/check_numbers.py`, `checks/check_assertions.py`, `checks/check_citations.py` and `checks/check_style.py` check numbers, the result sentences, citations and writing style. `checks/check_assertions.py` compares each sentence that states a sign, a range, a count or an extreme with `results/claims.json`, using the rows of `checks/text_assertions.tsv`.
5. `tectonic` compiles `report/report.tex`, and the logs must hold no undefined reference, citation or macro.
6. The PDF text must hold no `??`, and every number in it must come from a generated file, the allowlist or a document position.
7. The PDF is copied to `report/report.pdf`.

With `SOURCE_DATE_EPOCH=1797717121` (2026-12-19 21:52:01 UTC), the time of the original build, the rebuilt PDF is byte-identical to the shipped `report/report.pdf`. Without it, only the creation date and the file ID differ.

The build skips four checks that need the private development history or files that are not shipped. The commit checks in `check_results.py` and `check_figures.py` are ignored, but a check that crashes still fails the build. `check_runs.py` is not run, because it needs the model weights. The fourth check compared allowlist quotes with design notes that are not shipped. Instead, each line of `checks/literal_allowlist.txt` cites a file and line of this repository as its source. The `scripts/build_report.py` script is the original build and does not work without that history.

## Tests

Run the test suite with:

    python tests/run_tests.py

It covers the model, the SNR estimators, the JPEG2000 baseline, the claim rule, the number checks and the style checks. Tests that needed files or the git history of the development repository are not shipped. The number-check tests use small test folders and do not read the real report.

Some generated files cite a design label, such as D41. `docs/DESIGN_NOTES.md` explains each one.

## Claim rule

A sign is claimed only where the three seeds agree in sign and the absolute mean exceeds the seed range.

## Notes

The `git_commit` fields in `runs/` and `results/` refer to the private development repository. They do not exist in this repository.

## Author

Efe Olgun, Bogazici University, Deep Learning, Fall 2026.
