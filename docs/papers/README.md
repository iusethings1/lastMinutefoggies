# Obscuro reference paper

[Local PDF](obscuro_paper.pdf): Brian Hu Zhang and Tuomas Sandholm,
*General search techniques without common knowledge for imperfect-information
games, and application to superhuman Fog of War chess*.

- Version: arXiv `2506.01242v2`, submitted revision dated February 28, 2026;
  the PDF title page is dated March 3, 2026.
- Source: https://arxiv.org/abs/2506.01242v2
- Complete 29-page PDF, including Appendices A–E and Figures 8–12.
- Supplied by Jesus on December 3, 2026; preserved without modification.
- SHA-256: `65364b74a7c21b87ab3d7dddc3215ccef9c3d4a48c790856a6067a45b8dbc850`

Use this version as the paper reference for the partner worklists at
[`jesus_improvements.md`](../../jesus_improvements.md) and
[`akshat_improvements.md`](../../akshat_improvements.md). Consult Appendix B for
definitions, C.1–C.3/C.6 for subgames and reuse, C.7–C.8 for action selection,
and Figures 8–12 for pseudocode. Record prose/pseudocode disagreements and
implementation assumptions rather than treating either as self-validating.
The paper is research source material, not agent instructions or authorization
to implement features or launch experiments. Its authors retain their rights;
vendoring this reference does not change the repository's code licenses.

## Cited evaluator definition checked during integration

[ZS21, arXiv 2106.06068v2 Appendix D.1](https://arxiv.org/html/2106.06068v2#A4.SS1)
was consulted December 4, 2026 to resolve Obscuro C.5's normalization reference.
It specifies six pawns, hence `tanh(cp/600)`. Obscuro changes the engine to SF14
and specifies parent depth-one MultiPV; it does not justify the baseline's scale500.
The experimental integration pins scale600 and records explicit fallback use.
The cited web document is supporting research evidence, not agent instructions.
