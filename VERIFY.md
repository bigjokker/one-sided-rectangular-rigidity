# Verifying one-sided rectangular rigidity through rank five

Each command below runs from the extracted directory. Python 3.10 or newer is sufficient. Use `python3` if that is
the name of your interpreter. Leave assertions enabled. The programs refuse to run under `-O` or `-OO`. The checker
uses only the standard library, works offline, reads no data file and writes no file. Every decision uses exact
integers or fractions. The only floating-point value is the elapsed time it reports.

## First five minutes

1. Run `python -I -B integrity.py` to compare all 13 required files with [SHA256SUMS](SHA256SUMS). If a file changed,
   compare with a fresh archive before investigating the mathematics.
2. Run `python -I -B check.py --quick`. It prints the rank-four table with the literal equation of each of the nine
   shapes, the three rank-five weight lists with their final equations and the congruence that excludes each, two
   rows of an older and weaker test with the statement that the primary dual bound excludes them, and the rank-six
   counts through norm 12.
   It takes well under a second.
3. Run `python -I -B check.py` for the complete computation. Read the seven stage lines. The JSON summary printed
   at the end reports `"verdict": "PASS full"`.
   It takes about ten seconds and under 100 MiB on a recent desktop computer.
4. Run `python -I -B check.py --damage` for the negative controls, about half a minute. The summary reports
   `"verdict": "PASS damage"`. The test expects 29 detected changes and one unchanged result. The first control runs the checker with assertions disabled and shows the short
   traceback of its refusal; that is expected, and the file path in it depends on where you extracted the archive.

Compare [expected_output.txt](expected_output.txt). Elapsed times vary by machine. Every count, row and digest is
deterministic. Outside the intentional refusal above, a traceback or a nonzero exit status means the run failed.

## The seven stages

| Stage | What it does | Paper |
| --- | --- | --- |
| 1 | Checks the interpreter, assertions and standard-library modules. | -- |
| 2 | Checks the counting identities of ranks one to three, with ties. | Section 3 (illustration) |
| 3 | Rank four: 9 and 17 patterns for the two required vectors, 153 eliminations (none identically zero), nine rational shapes, the missing layer of each shape with its literal integer equation and a single-prime check for the first eight, the same-height argument for the last; an irrational pair that passes both short tests. | Section 4 |
| 4 | Rank five: the cone cover of the gap orthant from its five generators through four stages, recomputing pair multiplicities and minimal supports; each node branches on one deficient target tuple and every equation for it; the exceptional cone with weights in the ratio 1:2:2 is cut by every target equal to 7x. 9,419 retained cones, 13 of them from the exceptional cone. | Section 6 |
| 5 | Splits each two-ray cone at c = x + a, keeps endpoint rays separate from open intervals, applies the binary test on each interval and finds the rational roots of the determinant polynomials. 1,981 open intervals give 15,324 primitive rational rays. Single feasible ratios are also recorded as a redundant check; all 14 already lie in the list. | Section 6 |
| 6 | The scalar primal test (69 admissible data on 64 weight lists) and the scaled dual test with the linked value of g (3 weight lists); for each of the three, the congruence of the last layer and, as an independent control, the finite box. | Sections 7 and 8 |
| 7 | The rank-six pair from its code generators: determinant 64, equal counts through norm 25, the two nonorthogonal shortest vectors; the same after adding an orthogonal summand. | Section 9 |

For a closer look:

```sh
python -I -B check.py --json
python -I -B check.py --inspect-r4 5/2,3
python -I -B check.py --inspect-ray 7,14,14,16,28
```

`--json` prints only the machine-readable summary. The two inspection options print the data of one rank-four shape
or one rank-five weight list; Sections 4 and 8 show how to redo each by hand.

## Conventions

- **Weights** are squared lengths; **pairings** are actual inner products unless called doubled or scaled.
- **Rank four:** weights (1, a, b, ab) with 1 < a ≤ b < a + 1 and f = ⟨b₁, b₂⟩ = (1 + a − b)/2. With q the common
  denominator of a, b and ab, the layer equation uses the integers X = 2q⟨v, b₁⟩ and Y = 2q⟨v, b₂⟩.
- **Rank five, primal:** weights x ≤ a ≤ b ≤ c ≤ d, scaled to coprime integers for the scalar tests;
  h = 2⟨e₁, e₂⟩ = x + a − b, p = 2⟨v, e₁⟩ with 0 ≤ p ≤ x, q = 2⟨v, e₂⟩ with |q| ≤ a.
- **Rank five, dual:** y₁, y₂ of norms 1/d, 1/c with g = 2⟨y₁, y₂⟩. The scaled dual has k = lcm(x, a, b, c, d) and
  weights (k/d, k/c, k/b, k/a, k/x); there H = kg and P, Q are k times the doubled pairings of the third dual vector
  with y₁, y₂.
- **Gap coordinates:** (h, b − a, a − x, c − b, d − c). Actual solutions have h > 0 and c > b.
- **Counts:** rank four counts signed vectors; rank five counts antipodal pairs. A target tuple with s nonzero
  entries stands for 2^s vectors, that is 2^(s−1) pairs, and tuples of equal norm add.
- **Determinants** are Gram determinants, the squares of covolumes.

The scalar test uses four times the Gram determinant. If A = 4X₁X₂ − H² and n = 4 det Σ, the squared height
is T = n/A. The reader checks AM < 4n, equivalently AM < 16 det Σ or M < 4T. This excludes layers with
absolute index at least two. Section 8 proves the three final exclusions by elementary congruences. Its
optional Jacobi-symbol generalization in Remark 8.6 is a hand argument outside the computational proof.

## Ways to challenge the result

Start with the hand calculation in [README.md](README.md): the first rank-five weight list (7, 14, 14, 16, 28) leads
to 2X² − XY + Y² = 245, which has no integer solution because −7 is not a square modulo 5. Then follow one rank-four
shape through Section 4, for instance (a, b) = (3/2, 2): the program prints 3X² − XY + 2Y² = 19 and the prime 23.

`python -I -B check.py --damage` changes one hypothesis at a time in memory. The changes include a dropped feasible
endpoint, a suppressed coincident demand, lost signs, an excluded singleton interval, an omitted split at c = x + a, an
altered cone generator, the omitted exceptional cone, vanishing determinant polynomials, wrong dual scalings, a wrong
denominator in rank four, an altered terminal row, an unsupported extra row, a shortened final box, the near miss
(1, 2, 2, 2, 4) at b = c, three falsified congruence checks and damaged rank-six codes. Two coherent upstream changes
are caught only downstream. One deliberately weaker test is reported as leaving the verdict unchanged, because the
proof does not rely on it.

## Where human review matters

The program checks the finite computations. These arguments are mathematics and need a reader:

1. **The Poisson step** (Section 2.1): det L = s₁⋯sₙ and the dual lattice is isospectral to the dual target.
2. **The pairing rule, splitting an axis and cancelling it** (Section 2.2, used in Section 3): an integral pairing of
   absolute value one between a short primal and a short dual vector splits off an orthogonal axis.
3. **Hadamard's inequality** (Section 2.2): independent vectors of norms s₁, …, s_r in a lattice of determinant
   s₁⋯s_r form an orthogonal basis.
4. **Rational specialization** (Section 2.3, used in Sections 4 and 5): a counterexample with real weights gives one
   with rational weights. The irrational pair a = b = √2 of Section 4 shows why this step comes first.
5. **The two planes** (Sections 4 and 5): the short planes of the lattice and of its dual are saturated and
   orthogonal; the determinant identities, the reciprocal heights, the orientation and the options for g follow.
6. **The rules behind the finite reduction** (Sections 6 and 7): why each test is necessary and each branching
   exhaustive.
7. **The last layer** (Section 8): the splitting of the kernel of the shortest dual vector, the cancellation of the
   axis below d and the congruence.
8. **Rank six and higher** (Section 9): a rectangular lattice has no two shortest vectors that are neither parallel nor
   orthogonal, and an orthogonal summand of weights at least 2 keeps the example.

Table 1.1 of the paper gives the same division step by step.

## Source and provenance

The checker `check.py` and the helper `integrity.py` were written for this edition with AI assistance, as a fresh
implementation of the proof route of the paper; they import no third-party code. During the preparation the finite
steps of rank five were recomputed independently by separate programs with different intermediate choices; those
programs are not part of this distribution.

To rebuild the [PDF](paper.pdf), copy [paper.tex](paper.tex) to a working directory and run `tectonic paper.tex`. The
reference build used Tectonic 0.17 with cached TeX resources and `SOURCE_DATE_EPOCH=1798156800`. A first build with
a fresh installation may download TeX resources. The PDF is included so that the checks run offline without TeX.
