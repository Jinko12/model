`summary_reference.json`: per-dataset statistics (count, sum, sum of squares, largest absolute value) of every dump of the test
deck, run with the Puffin binary that produced the results of the paper (24 MPI ranks x 2 OpenMP threads). Made with
`summarise_dumps.py`. The tri3pole build of this repository reproduced the paper binary's dumps to a relative difference of 9e-16
(154 of 168 datasets bitwise identical; the rest differ by the summation order of OpenMP).
