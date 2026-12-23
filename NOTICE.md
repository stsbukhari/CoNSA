# Notice

CoNSA builds on the **Cognitive Systems Toolkit (CST)** and uses it as a library.

- CST (Java): https://github.com/CST-Group/cst, http://cst.fee.unicamp.br. Developed at the
  University of Campinas (UNICAMP) by the group of Prof. Ricardo Gudwin. LGPL-3.0.
- CST-Python: https://github.com/H-IAAC/CST-Python, the official Python port by H.IAAC, UNICAMP
  (DOI 10.5281/zenodo.14057065). LGPL-3.0. CoNSA depends on the `cst_python` package from PyPI
  for `Codelet`, `MemoryObject`, `Mind`, `CodeRack` and `RawMemory`; no CST-Python source is
  copied into this repository.

CoNSA's own additions (Idea, Category/Habit values, ConsaCodelet, CycleMind, the spotlight
controller, the knowledge-representation layer and the reference architecture) were written
from scratch in Python, following the concepts and names of CST so that CST users can read
CoNSA code directly.

References:

- Paraense, A. L. O., Raizer, K., de Paula, S. M., Rohmer, E., Gudwin, R. R. (2016). The cognitive
  systems toolkit and the CST reference cognitive architecture. *Biologically Inspired Cognitive
  Architectures*, 17, 32-48.
