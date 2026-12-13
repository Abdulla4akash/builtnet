# Fewer households, more neighbours

**When distance limits reverse income-group differences in neighbour degree**

S M Abdulla Al Mamun · Research manuscript · 13 December 2026

[Read the 44-page paper](main.pdf) · [LaTeX source](main.tex) · [Figures](figures/) · [Tables](tables/) · [Bibliography](references.bib)

The paper compares neighbour counts for residents in the highest and lowest local household-income fifths. It uses 6,478,034 synthetic residents in 64 localities in Virginia and Massachusetts. The analysis concerns the rules used to construct a network. The records do not measure actual social contact.

## Reading guide

- The main text explains the distance rule, household size weights and the effect of combining layers.
- Appendices A–G give derivations, sensitivity checks, examples and locality results.
- Pages 35–41 add seven exploratory checks. They cover all five income groups, degree distributions, individual gains, household composition, distance thresholds across weights, fixed-layer combinations and the information needed to rule out a reversal.
- References start on page 42.

## Rebuild the typeset paper

The supplied tables, figures, numerical labels and formatted references are complete. From this directory with Tectonic 0.17.0 or a compatible installation, run

~~~sh
mkdir -p build
SOURCE_DATE_EPOCH=1797120000 TZ=UTC tectonic --outdir build main.tex
~~~

The output is build/main.pdf. Tectonic may need to download TeX resources on its initial run. Once the resources are cached, use the -C option for an offline build. To verify the provided files on macOS, run

~~~sh
shasum -a 256 -c SHA256SUMS
~~~

This directory contains the manuscript and all of its typesetting inputs. It does not include individual records, network edges or the separate analysis archive.

## Data attribution

The study derives summaries from the [Virginia](https://doi.org/10.18130/V3/5LSDCY) and [Massachusetts](https://doi.org/10.18130/V3/ZB0SGL) synthetic populations by Mortveit and colleagues, distributed by the University of Virginia Dataverse under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The study selected localities, constructed networks and computed group comparisons.
