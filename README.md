# The bit cost of exact one-batch ridge unlearning

Peiwei Wu and Qian Peng · First released December 28, 2026

[Revised manuscript source](main.tex) · [Verification program](verify.py) · [Citation](CITATION.cff) · [Checksums](SHA256SUMS.txt)

**The [PDF](main.pdf) is the unchanged first release.** The results and proofs below are in the revised source. The PDF has not been rebuilt from this revision. The [archived release](https://doi.org/10.5281/zenodo.25747914) includes the original source and program.

## Main result

A learner must be ready for any one request to remove $k=\lfloor n/4\rfloor$ rows. For $d\ge1$, $n\ge4d$ and $0<\varepsilon\le1$, set $M=d(d+1)/2$, $D=M+d$ and $L=(D/2)\log_2(1/\varepsilon)$. Theorem 1 gives

$$
\lceil L\rceil-8D \le B_k^* \le B_{\rm all}^* \le \lceil L\rceil+6D .
$$

Here $B_k^*$ is the minimum persistent bit budget for a specified size $k$. For $B_{\rm all}^*$ a single learner must support any one batch size from 1 to $n$, unknown at training time. If $4d\mid n$, the lower bound improves to $\lceil L\rceil-7D$. The additive term remains undetermined. The exact zero-bit threshold is $\varepsilon=1/4$.

Each real row satisfies $\lVert x\rVert_2\le\sqrt d$ and $|y|\le1$. For each training sample $S$ of at most $n$ rows with $\sum_S xx^\top\preceq nI$, use

$$
f_S(w)=\tfrac12\lVert w\rVert_2^2+\tfrac1{2n}\sum_{(x,y)\in S}(y-x^\top w)^2 .
$$

The denominator stays fixed. Expected excess over the empirical minimum is at most $\varepsilon$ on every admissible input at each required size. Every bit carried forward counts, including saved randomness. The prediction is deterministic given the state and public parameters.

The learner does not know the request at training time. For each batch fixed independently of training coins, the updater sees only the state, deleted rows and fresh coins. The entire updated state has the distribution of fresh training, averaged over both sources of randomness. This gives no guarantee conditional on a previous release, for adaptive requests, or for differential privacy. Repeated requests use the separate schemes in Section 5. The updater receives no external counter. The construction allows exact real transition probabilities and unrestricted computation. The coefficient and lift searches may be very large.

## Reading the revised proof

- Section 2 turns marginal accuracy into a cover. Its two parameters are the mean response and an inverse matrix. Proposition 2 covers $n\ge3d$ and $1\le k\le n-2d$. Its lower bound retains the leading precision coefficient even for singleton deletions at fixed $d,n$. Its offset can depend on $n$.
- Section 3 uses a fourth-power trigonometric kernel and one modular residue. The learner for fewer than $n$ rows makes an extra zero-centered draw. The updater operates on the residue without decoding.
- Section 4 cuts off unstable eigendirections. A bound on the noise applied to each fixed vector suffices, including when decoding can fail.
- Section 5 gives two schemes for sequences fixed independently of all coins. Each prefix has the fresh marginal state law and expected excess at most $\varepsilon$. Neither scheme specifies a joint law of releases. With public integers $b,J\ge1$, $bJ\le n$, Proposition 8 allows batches of sizes divisible by $b$ removing at most $bJ$ rows in total. It uses one extra zero-centered draw per deleted unit and $\lceil L+(D/2)\log_2((J+1)/2)\rceil+6D$ bits.
- Proposition 9 uses differences of Poisson counts to support any fixed sequence of arbitrary batch sizes in $\lceil D\log_2(\sqrt d/\varepsilon)\rceil+8D$ bits, independently of the number of requests. This costs more per precision bit. For arbitrary batches choose the smaller budget between this bound and Proposition 8 with $b=1,J=n$.
- Theorem 10 separates long sequences from one batch. For $n\ge 8d$, any scheme for all fixed legal sequences with the same updater on every call needs at least $((D-1)/2)\log_2(1/\varepsilon)+\log_2\min\{n/d,1/\varepsilon\}-27D$ bits. For $n\ge d/\varepsilon$ in this range the precision coefficient is at least $(D+1)/2$ at fixed $d$. The optimal coefficient for unrestricted lengths remains undetermined.

The first release treated $d\ge2$, $4d\mid n$ and $k=n/4$ with offsets $-15D$ and $+22D$. The revised source removes the divisibility requirement, extends the batch range and replaces the sixth-moment argument. The sequence results are also new to the revised source. It also compares the result with fixed-grid deletion and continuous-state continuation bounds. The title and first-release date are unchanged.

## Reproduce the checks

Run with Python 3.9 or later and the standard library, with assertions enabled.

~~~sh
OMP_NUM_THREADS=1 python3 -I -B verify.py
~~~

The program uses integers and rational arithmetic. It compares exact distributions on a toy group of order 16 using polynomials modulo $X^{32}+1$. It exercises off-grid centers, a reversed sign, omission of the second draw and frequency aliasing. A separate five-dimensional code checks collisions on a shifted ball at a different scale. The code also compares successive requests with a merged request at the same total noise count. For the Poisson scheme it checks the rate identities and convolution powers through degree four for all subsets of eight rows. A finite Markov chain tests the stopped squared-error identity and loop erasure. Other examples check the response geometry, cyclic requests, scalar moments, spectral threshold and budget arithmetic. A successful run ends with `PASS: exact one-batch ridge unlearning checks`.

These examples are finite regression checks. They neither implement the unrestricted sampler at theorem scale nor certify the general bounds. The proof needs no external data or computation.

## Build and integrity

The first-release PDF was built with pdfLaTeX from TeX Live 2026. The bibliography is in the source. A standard installation with Latin Modern, AMS packages, `geometry`, `booktabs` and `hyperref` suffices.

Check the distributed files before rebuilding. On macOS use `shasum -a 256 -c SHA256SUMS.txt`. On Linux use `sha256sum -c SHA256SUMS.txt`. The manifest covers the other five files.

To build the revised source separately without changing the first-release PDF, run

~~~
mkdir -p build
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
~~~

The result is `build/main.pdf`. PDF bytes can vary with TeX and font versions.

## Citation

Peiwei Wu and Qian Peng. *The bit cost of exact one-batch ridge unlearning*. December 28, 2026. [Zenodo concept DOI](https://doi.org/10.5281/zenodo.25747913) · [GitHub repository](https://github.com/zxcipo753/exact-ridge-regression-unlearning-certifiable-bounds).

Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au).
