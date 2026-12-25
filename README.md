# One-sided rectangular rigidity through rank five

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25622743.svg)](https://doi.org/10.5281/zenodo.25622743)

**bigjokker · Computer-assisted research preprint · Version 1.0.0 · 25 December 2026**

[Read the paper](paper.pdf) · [Check the results](VERIFY.md) · [TeX source](paper.tex) · [Cite this edition](CITATION.cff)

Suppose you know every squared length in a lattice and how often it occurs. Can you tell whether the lattice
has an orthogonal basis?

## Main result

**Yes through rank five.** Call a lattice with an orthogonal basis *rectangular*. If one of two lattices
of rank at most five is rectangular and their squared lengths agree with multiplicities, the two lattices
are isometric. The squared lengths of the basis vectors can be any positive real numbers, including repeats.

Equivalently, a flat torus of dimension at most five with the same Laplace spectrum on functions as a rectangular
torus is isometric to it. [Rydell asked this question in 2020](https://gupea.ub.gu.se/server/api/core/bitstreams/27343d34-fb1f-4b4e-b381-70451449a542/content#page=33).
If both lattices are known to be rectangular, rigidity holds in every rank.

## What changes in rank six

Take the integer vectors in six coordinates whose residues modulo two belong to one of two binary linear codes.

| Code generators | Words of weights 0, 2, 4, 6 | Geometry of the lattice |
| --- | --- | --- |
| `110000`, `001100`, `000011` | 1, 3, 3, 1 | Isometric to √2 · ℤ⁶ |
| `101000`, `001010`, `010111` | 1, 3, 3, 1 | No orthogonal basis |

The two lattices have identical length counts because a coordinate permutation matches the integer vectors
over any two words of equal weight. In the second lattice, two shortest vectors
`(1,0,1,0,0,0)` and `(0,0,1,0,1,0)` have inner product 1. Shortest vectors along different axes of a
rectangular lattice would be orthogonal. Appending identical orthogonal axes of squared length 2 preserves
this example in every higher rank.

This pair appears in [Nilsson, Rowlett and Rydell, Proposition 3.14](https://arxiv.org/abs/2110.09457v2).
They also state the equal-weight case through rank five and attribute it to Conway. We make no priority claim.

## A calculation you can check by hand

The finite part of the proof in rank five ends with three weight lists. The first is (7, 14, 14, 16, 28). There the
argument needs two integers X, Y with

    2X² − XY + Y² = 5 · 7² = 245.

Multiplying by 8 gives (4X − Y)² + 7Y² = 1960. This number is divisible by 5. If 5 did not divide Y, then −7 ≡ 3 would be a square
modulo 5. The squares modulo 5 are 0, 1 and 4. So 5 divides Y, then X, and then 25 divides 245, which is false.
Section 8 of the paper explains where the equation comes from, and the other two lists work the same way modulo 19
and 41.

To see the computer check of this and the other final steps, extract the archive, open a terminal in the folder
containing `check.py`, and run

```sh
python -I -B integrity.py
python -I -B check.py --quick
```

Use Python 3.10 or later. The program uses only the standard library. On systems where the interpreter is called
`python3`, use that name in each command.

## Full verification

```sh
python -I -B check.py
python -I -B check.py --damage
```

The full run rebuilds the finite lists in seven stages. Look for `"verdict": "PASS full"`.
The damage run detects 29 deliberately introduced errors and records one weaker test that leaves the result
unchanged. Compare [the expected output](expected_output.txt) and read [the verification guide](VERIFY.md).

## Reading the proof

- Sections 2–5 explain why the dual lattice, the passage to rational weights and two short planes restrict a possible counterexample.
- Sections 6–7 reduce rank five to 15,324 weight lists and then to three. Appendix A follows one branch from the first cut to its final row.
- Section 8 excludes all three by hand. Remark 8.6 gives a common explanation for the arithmetic obstruction.
- Section 9 checks the rank-six example. Section 10 separates the finite computations from the arguments that need mathematical review.

## Authorship and reuse

Please cite bigjokker, *One-sided rectangular rigidity through rank five*, version 1.0.0 (2026). The author used AI
assistance in the research, proofs, programming, testing, writing and internal review. This edition has no
independent human referee report.

The [licenses](LICENSE.md) cover the Python code under MIT and the paper, source, documentation and expected output
under CC BY 4.0.
