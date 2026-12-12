# Test set

`test.csv` is committed here exactly once, tagged `test-frozen`, before the first training run.
It is never edited afterwards: `git log -- data/test/test.csv` must show a single commit.
A labeling error found later is described in the error analysis, not fixed.

Columns and rules: [../README.md](../README.md).
