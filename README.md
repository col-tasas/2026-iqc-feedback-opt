<!-- PROJECT SHIELDS -->
[![arXiv][arxiv-shield]][arxiv-url]
[![MIT License][license-shield]][license-url]
[![LinkedIn][linkedin-shield]][linkedin-url]
[![Scholar][scholar-shield]][scholar-url]
<!-- [![finalpaper][finalpaper-shield]][finalpaper-url] -->
<!-- [![Webpage][webpage-shield]][webpage-url] -->
<!-- [![ResearchGate][researchgate-shield]][researchgate-url] -->

# A Generalized Plant Perspective on Linear-Convex Feedback Optimization

This repository contains the implementations from our paper

> F. Jakob and A. Iannelli. "A Generalized Plant Perspective on Linear-Convex Feedback Optimization." arXiv preprint. arXiv:2606.14471 (2026).

## Installation

This repository was developed and tested using Python 3.11. Clone the repository and install the dependencies:

```
pip install -r requirements.txt
```

To run the notebooks, you additionally need Jupyter (`pip install jupyter`) or an editor with notebook support.

The LMIs are parsed with CVXPY and solved with MOSEK. An academic MOSEK license can be requested [here](https://www.mosek.com/products/academic-licenses/).

## Running the code

The `notebooks` directory contains one notebook per numerical result of the paper:

| Notebook | Result |
|---|---|
| `tables_1_2.ipynb` | Tables I and II: certified gains of the gradient-flow controller |
| `fig_3.ipynb` | Fig. 3: certified performance of the gradient-flow controller |
| `fig_4.ipynb` | Fig. 4: comparison to synthesized dynamic controllers |
| `fig_5.ipynb` | Fig. 5: constrained OSS problem |
| `table_3.ipynb` | Table III: compute times for the multicore processor |
| `fig_7.ipynb` | Fig. 7: closed loop of the multicore processor |

The `src` directory contains the IQCs, the analysis and synthesis LMIs, and the example plants.

The synthesized controllers are stored as `.npz` files next to the notebooks. To synthesize a controller again, delete its file and rerun the notebook.

Note that the IQC synthesis is sensitive w.r.t. its numerical parameters. Careful tuning is recommended.

## Contact
🧑‍💻 Fabian Jakob

📧 [fabian.jakob@ist.uni-stuttgart.de](mailto:fabian.jakob@ist.uni-stuttgart.de)



[license-shield]: https://img.shields.io/badge/License-MIT-T?style=flat&color=blue
[license-url]: https://github.com/col-tasas/2026-iqc-feedback-opt/blob/main/LICENSE
[webpage-shield]: https://img.shields.io/badge/Webpage-Fabian%20Jakob-T?style=flat&logo=codementor&color=green
[webpage-url]: https://www.ist.uni-stuttgart.de/de/institut/team/Jakob-00004/
[arxiv-shield]: https://img.shields.io/badge/arXiv-2606.14471-t?style=flat&logo=arxiv&logoColor=white&color=red
[arxiv-url]: https://arxiv.org/abs/2606.14471
[finalpaper-shield]: https://img.shields.io/badge/IEEE-Paper-T?style=flat&color=red
[finalpaper-url]: https://google.com
[researchgate-shield]: https://img.shields.io/badge/ResearchGate-Fabian%20Jakob-T?style=flat&logo=researchgate&color=darkgreen
[researchgate-url]: https://www.researchgate.net/profile/Fabian-Jakob-4
[linkedin-shield]: https://img.shields.io/badge/Linkedin-Fabian%20Jakob-T?style=flat&logo=linkedin&logoColor=blue&color=blue
[linkedin-url]: https://de.linkedin.com/in/fabian-jakob
[scholar-shield]: https://img.shields.io/badge/Google-Scholar-T?style=flat&logo=googlescholar&color=blue
[scholar-url]: https://scholar.google.com/citations?user=WQsMJp0AAAAJ&hl=en
