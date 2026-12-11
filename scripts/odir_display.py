"""Display metadata and cutoff comparisons for the Streamlit results view."""

from dataclasses import dataclass

from src.calibration import BAND_MARGIN, BORDERLINE, FLAGGED, NOT_FLAGGED


@dataclass(frozen=True)
class CategoryDisplay:
    code: str
    role: str
    display_name: str
    plain_description: str
    eyecare_note: str


CATEGORIES = (
    CategoryDisplay(
        "N", "baseline", "Typical retinal appearance (baseline check)",
        "This reference score tracks how closely the photos match the dataset's typical retinal appearance.",
        "An eye examination can assess features outside the scope of the photos and model.",
    ),
    CategoryDisplay(
        "D", "finding", "Diabetic retinal signs",
        "This pattern concerns retinal blood vessel changes associated with diabetes and cannot diagnose diabetes.",
        "An eye-care professional can examine the retinal blood vessels during a dilated eye exam.",
    ),
    CategoryDisplay(
        "G", "finding", "Optic nerve signs (glaucoma pattern)",
        "This pattern concerns the appearance of the optic nerve where it meets the retina.",
        "An eye-care professional may examine the optic nerve and measure eye pressure.",
    ),
    CategoryDisplay(
        "C", "finding", "Lens clouding signs (cataract pattern)",
        "Lens clouding can make the retinal photo look hazy and obscure structures deeper in the eye.",
        "An eye-care professional can check the lens for clouding with a slit-lamp exam.",
    ),
    CategoryDisplay(
        "A", "finding", "Central retina signs (AMD pattern)",
        "This pattern concerns the macula, the part of the retina used for sharp central vision.",
        "An eye-care professional may examine the macula during a dilated eye exam.",
    ),
    CategoryDisplay(
        "H", "finding", "Blood-pressure vessel signs (hypertensive pattern)",
        "This pattern concerns retinal blood vessel changes associated with high blood pressure and cannot diagnose hypertension.",
        "An eye-care professional can examine the retinal blood vessels for changes.",
    ),
    CategoryDisplay(
        "M", "finding", "High-nearsightedness retinal signs (myopic pattern)",
        "This pattern concerns stretching or thinning of the retina associated with severe nearsightedness.",
        "An eye-care professional may check the central and outer retina during a dilated exam.",
    ),
    CategoryDisplay(
        "O", "finding", "Other retinal abnormalities",
        "This broad research category covers varied findings outside the six named finding groups.",
        "An eye-care professional may review the photos alongside a dilated retinal exam.",
    ),
)
DISPLAY_BY_CODE = {category.code: category for category in CATEGORIES}
NO_FINDINGS = "No ODIR disease pattern crossed its research cutoff."


def describe_signal_relative_to_cutoff(
    score: float, cutoff: float, band: str, borderline_margin: float = BAND_MARGIN,
) -> str:
    """Describe the existing band's score position without assigning a new band."""
    if band == FLAGGED:
        if score - cutoff >= max(0.15, borderline_margin * 3):
            return "Clearly above research cutoff"
        return "Above research cutoff"
    if band == BORDERLINE:
        return "Near cutoff (slightly above)" if score >= cutoff else "Near cutoff (just below)"
    if band == NOT_FLAGGED:
        return "Well below research cutoff" if cutoff - score >= 0.15 else "Below research cutoff"
    raise ValueError(f"Unknown score band: {band}")


def cutoff_bar_position(score: float, cutoff: float) -> float:
    """Map each side of the cutoff to half the bar, with equality at its center."""
    if score == cutoff:
        return 0.5
    if score < cutoff:
        return 0.5 * score / cutoff
    return 0.5 + 0.5 * (score - cutoff) / (1 - cutoff)
