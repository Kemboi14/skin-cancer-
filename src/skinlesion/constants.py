"""Label set and shared constants for HAM10000."""

# HAM10000 diagnostic categories (the `dx` column), in a fixed order that
# defines the model's output indices. Never reorder: checkpoints depend on it.
CLASSES: list[str] = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

CLASS_NAMES: dict[str, str] = {
    "akiec": "Actinic keratosis / intraepithelial carcinoma (Bowen's disease)",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesion",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevus",
    "vasc": "Vascular lesion",
}

# Malignant or pre-malignant categories (for reporting only).
MALIGNANT: frozenset[str] = frozenset({"akiec", "bcc", "mel"})

MELANOMA = "mel"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DISCLAIMER = (
    "RESEARCH / EDUCATION ONLY - NOT A MEDICAL DEVICE. This software has not been "
    "clinically validated or approved by any regulator and must not be used to "
    "diagnose, screen for, or rule out skin cancer or any other condition. Its "
    "outputs can be wrong, including for melanoma. If you are worried about a "
    "skin lesion, see a dermatologist or other qualified clinician."
)
