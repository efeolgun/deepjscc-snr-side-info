# SNR Side Information in Deep JSCC: Gain Versus Estimation Loss

This repository holds the code, results and report of a course project by Efe Olgun. The project studies a deep joint source-channel coding network (DeepJSCC) with attention modules, called ADJSCC. The network takes the channel signal-to-noise ratio (SNR) as an input. A real receiver can only estimate the SNR, for example from pilot symbols. The question is when the gain of the SNR input is larger than the loss caused by an estimated SNR. The main results, copied from the abstract of the report:

> I compare my model `adj` with one trained the same way whose SNR input is always 10 dB. Their difference in image quality (PSNR) is the gain $G$. The loss $L$ is what `adj` loses with a wrong SNR, from a fixed offset or $N$ pilots. The bandwidth ratio $k$/$n$ does not count the pilots. Clear means that three seeds agree in sign and their mean exceeds their range. At $k$/$n$ = 1/12 with additive white Gaussian noise (AWGN), $G$ is clear but small: 0.07 to 0.20 dB at SNRs of 0 to 20 dB. With one or two pilots, $L$ clearly exceeds $G$ at low SNR; from two up, $G$ clearly exceeds $L$ at high SNR. At $k$/$n$ = 1/6, $G$ is never clear and $G$ minus $L$ never clearly positive. $G$ and the mean $L$ of `adj` are both at most 0.77 dB on AWGN at SNRs of 0 to 20 dB. So `adj` depends little on its SNR input. A wrong SNR also costs it less than a digital JPEG2000 link in every test.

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

Install the packages with `pip install -r requirements-lock.txt`. Put the CIFAR-10 files in `data/` and the 24 Kodak photos in `data/kodak/`. The code does not download them.

Train one model, for example the ADJSCC model on AWGN with c = 8 and seed 0:

    python scripts/train.py --channel awgn --c 8 --kind adj --seed 0

Train all 64 models, three at a time:

    python scripts/run_queue.py --workers 3

Evaluate each suite. The suites are V1, V2, V3, V45 and V6:

    python scripts/evaluate.py V1

Compute the JPEG2000 baseline, which gives `results/V7.csv` and `results/V8.csv`:

    python scripts/baseline_jpeg2000.py encode
    python scripts/baseline_jpeg2000.py analyze

Then make the numbers and figures:

    python scripts/claims.py
    python scripts/figures.py
    python scripts/design_numbers.py

Training and evaluation need a clean git tree, or the option `--allow_dirty`.

## Build the report and check the numbers

One command builds the report from the shipped results:

    python scripts/build_release.py

It needs Python with the packages of `requirements-lock.txt`, `tectonic` with its cached packages, and `swift` on macOS to read the PDF text. It runs these steps and stops at the first failure:

1. `scripts/claims.py` regenerates `results/claims.json`, `report/numbers.tex`, `report/litnumbers.tex` and `generated/` from `results/`. The build fails if one of them differs from the shipped file.
2. `scripts/design_numbers.py --check` confirms that `report/design.tex` matches the code.
3. `checks/check_results.py --final` and `checks/check_figures.py --final` check the result tables and the figures.
4. `checks/check_numbers.py`, `checks/check_assertions.py`, `checks/check_citations.py` and `checks/check_style.py` check numbers, the result sentences, citations and writing style. `checks/check_assertions.py` compares each sentence that states a sign, a range, a count or an extreme with `results/claims.json`, using the rows of `checks/text_assertions.tsv`.
5. `tectonic` compiles `report/report.tex`, and the logs must hold no undefined reference, citation or macro.
6. The PDF text must hold no `??`, and every number in it must come from a generated file, the allowlist or a document position.
7. The PDF is copied to `report/report.pdf`.

With `SOURCE_DATE_EPOCH=1796849456`, the time of the original build, the rebuilt PDF is byte-identical to the shipped `report/report.pdf`. Without it, only the creation date and the file ID differ.

The build skips four checks that need the private development history or files that are not shipped. The commit checks in `check_results.py` and `check_figures.py` are ignored, but a check that crashes still fails the build. `check_runs.py` is not run, because it needs the model weights. The allowlist no longer quotes the private plan files. Each allowlist line cites a file and line of this repository instead. The `scripts/build_report.py` script is the original build and does not work without that history.

## Tests

Run the test suite with:

    python tests/run_tests.py

It covers the model, the SNR estimators, the JPEG2000 baseline, the claim rule, the number checks and the style checks. The tests that used the private plan files, the pre-commit hook and the private git history are not shipped. The number-check tests use small test folders and do not read the real report.

Some comments cite a design decision by number, such as D41. `docs/DESIGN_NOTES.md` explains each one.

## Claim rule

A sign is claimed only where the three seeds agree in sign and the absolute mean exceeds the seed range.

## Notes

The `git_commit` fields in `runs/` and `results/` refer to the private development repository. They do not exist in this repository.

## Author

Efe Olgun, Bogazici University, Deep Learning, Fall 2026.
