"""Shared constants for PTB-XL experiments."""

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
TRAIN_FOLDS = (1, 2, 3, 4, 5, 6, 7, 8)
VAL_FOLD = 9
TEST_FOLD = 10

SAMPLING_RATE = 100  # records100
SEQ_LEN = 1000  # 10 s @ 100 Hz
N_LEADS = len(LEADS)
N_CLASSES = len(SUPERCLASSES)

# Anatomical lead adjacency used by the lead graph. Each lead links to its
# limb-lead neighbours and to the precordial leads it is adjacent to.
LEAD_EDGES = [
    ("I", "II"), ("II", "III"), ("I", "III"),
    ("aVR", "aVL"), ("aVL", "aVF"), ("aVR", "aVF"),
    ("I", "aVL"), ("II", "aVF"), ("III", "aVR"),
    ("V1", "V2"), ("V2", "V3"), ("V3", "V4"), ("V4", "V5"), ("V5", "V6"),
    ("I", "V1"), ("I", "V6"), ("II", "V2"), ("II", "V5"),
    ("V1", "V3"), ("V3", "V5"), ("V6", "aVF"),
]

PTBXL_DATASET = "physionet/ptbxl-electrocardiography-database"
