import os

# The need-KB gate and rewriter (models/kbtrigger.py) run inside the voice turn. With
# numpy's BLAS on every core they fight the audio pipeline for CPU and blow the prefetch
# budget, so pin BLAS to one thread. Must happen before numpy is first imported, which is
# why it lives here, at the top of the package.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
