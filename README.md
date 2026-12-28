# The bit cost of exact one-batch ridge unlearning

Peiwei Wu and Qian Peng · December 28, 2026 · v1.0.0

[Paper](main.pdf) · [LaTeX source](main.tex) · [Verification program](verify.py) · [Citation](CITATION.cff) · [Checksums](SHA256SUMS.txt)

How much of a ridge fit must a learner keep if it later has to delete a quarter of its training sample? A single finite state suffices. Its distribution after deletion agrees exactly with the distribution of fresh training on the retained rows. The prediction may incur a prescribed expected excess loss.

## Main result

Let $d\ge 2$ be an integer, let $n$ be a positive multiple of $4d$, and let $0<\varepsilon\le 1$. Write $D=d(d+3)/2$ and $L=(D/2)\log_2(1/\varepsilon)$. Theorem 1 bounds the minimum worst-case number of persistent bits by

$$
\lceil L\rceil-15D \le B^*(d,n,\varepsilon) \le \lceil L\rceil+22D .
$$

The leading precision coefficient is $d(d+3)/4$. The additive bounds are uniform in dimension and sample size.

Each real row satisfies $\lVert x\rVert_2\le\sqrt d$ and $|y|\le1$. For a sample $S$ of size $n$ or $3n/4$ the normalized Gram matrix satisfies $A_S\preceq I$. The objective is

$$
f_S(w)=\tfrac12\lVert w\rVert_2^2+\tfrac1{2n}\sum_{(x,y)\in S}(y-x^\top w)^2 .
$$

The original denominator $n$ is used throughout. At both sample sizes the expected excess over the sample minimum is at most $\varepsilon$ on every admissible input. The predictor is deterministic given the state and public parameters. Every persistent bit counts.

For each fixed batch of $n/4$ rows chosen independently of training randomness, the updater sees only the old state, the deleted rows and fresh coins. Equality of the entire state law averages over training and update randomness. The two training sizes may use different laws. The guarantee does not cover conditioning on an earlier release, adaptive or repeated deletions, or differential privacy. The construction allows exact real transition probabilities, arbitrary workspace and unrestricted computation.

## Reading the proof

- **Section 3** uses common deletion requests to distinguish the curvature matrix and the mean response. The rank-one example explains why distances between right-hand sides can give a misleading lower bound.
- **Section 4** constructs a single modular residue. The Fourier identity in equation (15) permits real shifts, including the independent zero-centered draw required at the smaller training size.
- **Section 5** controls the operator norm of the perturbation and bounds the loss even when decoding fails.

## Reproduce the checks

Use Python 3.9 or later with the standard library. Run from the directory containing the paper. Assertions must be enabled.

~~~
python3 -I -B verify.py
~~~

A successful run exits with status 0 and ends with `PASS: exact one-batch ridge unlearning checks`. The calculations are deterministic and require no downloads.

| Check | Finite instances |
| --- | --- |
| Fourier identity | 496 residue classes across five moduli. Two controls detect 1 and 4 colliding classes. |
| Updated state law | All 16 residues for each of 28 index pairs covering 22 distinct deleted submultisets. The wrong sign changes 27 distributions and omitting the zero-centered draw changes all 28. |
| Modular code | 65,536 two-coordinate trials. A separate five-dimensional code separates 1,093 lifts and has no kernel vector among 31,794 nonzero short differences. |
| Trace comparison | Even walk patterns of lengths 2 through 10 and direct fourth traces on 60,073 symmetric matrices of order four. |
| Response geometry | The opening example, 50 probe data sets, 544 fixed requests, 240 pairwise distances and the rank-one cancellation example. |
| Constants | Arithmetic inequalities and 80 choices of dimension and precision for the scale and bit budget. |

The state-law example uses $q=16$ and $s=2$. The five-dimensional code uses $q=2^{16}$ and $s=1$. These are distinct tests. The program checks selected identities and examples. The general memory and loss bounds rely on the proofs in the paper.

## Build and integrity

The PDF was built with pdfLaTeX from TeX Live 2026. The bibliography is in the source. A standard installation with Latin Modern, AMS packages, `geometry`, `booktabs` and `hyperref` suffices.

Check the distributed files before rebuilding. On macOS use `shasum -a 256 -c SHA256SUMS.txt`. On Linux use `sha256sum -c SHA256SUMS.txt`. The manifest covers the other five files.

To build a separate copy without changing the distributed PDF, run

~~~
mkdir -p build
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
~~~

The result is `build/main.pdf`. PDF bytes can vary with TeX and font versions.

## Citation

Peiwei Wu and Qian Peng. *The bit cost of exact one-batch ridge unlearning*. December 28, 2026. [GitHub repository](https://github.com/zxcipo753/exact-ridge-regression-unlearning-certifiable-bounds).

Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au).
