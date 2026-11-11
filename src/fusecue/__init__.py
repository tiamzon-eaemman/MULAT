"""FuseCue: driver drowsiness cue-fusion research pipeline (CMSC 190 pilot).

Pilot scope: data registration -> subject-wise splitting -> training-only
augmentation -> MediaPipe Face Landmarker extraction -> pilot reporting.
Feature computation (EAR, MAR, PERCLOS, head pose) and the multi-head
classifier are future phases and are intentionally not implemented here.
"""

__version__ = "0.1.0"
