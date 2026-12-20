# Test set

`test.csv` holds 150 real complaints (59 with Kazakh as the main language, 91 with Russian).
It was frozen before the reported models were trained: the commit tagged `test-frozen`
(2026-12-20 05:37) records its SHA-256 in HYPOTHESES.md, section 8:

    efab8316b37652566179e417e6838fac0c448a597df7726994e9b813a61011ad

The file was published later and is unchanged; check with `sha256sum data/test/test.csv`
(PowerShell: `Get-FileHash data/test/test.csv`). It is never edited: a labeling error found
later is described in the error analysis, not fixed. Columns and rules: [../README.md](../README.md).
