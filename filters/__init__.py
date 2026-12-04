"""
Selection filters of our data config (configs/data/math_code.json), one module per catalog dataset.

The pipeline (nanochat/datapipe.py) loads a filter from the string "filters.<module>:<function>" of
a source spec and calls it as function(document, record) -> bool on every formatted document: True
keeps the document. Filters only select; they never change a document.
"""
