# Real nanopore reads (Part 2)

Eight raw single-read `.fast5` files from an Oxford Nanopore MinION run
(genomic DNA, ligation kit SQK-LSK109, R9.4.1 flow cell, 4 kHz sampling, recorded 2018).

Source: test data of Oxford Nanopore's `ont_fast5_api` repository
(https://github.com/nanoporetech/ont_fast5_api, `test/data/hardlink/single_reads/`),
© Oxford Nanopore Technologies, distributed under the Mozilla Public License 2.0
(see `LICENSE-MPL-2.0.md`). Files are unmodified.

The signal is stored VBZ-compressed; reading it needs the `vbz-h5py-plugin`
package (installed automatically with `pod5`, or listed in `requirements.txt`).
