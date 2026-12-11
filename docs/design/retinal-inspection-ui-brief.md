# ODIR retinal inspection UI polish brief

**Status:** Implemented locally. The public deployment still needs verification before release.

## What the app did before this update

- The Streamlit results screen shows a plain-language findings summary, separates the `N` baseline from the seven findings, and provides a technical table with scores, cutoffs, and bands. It uses the active model's existing decisions.
- The photo viewer offers Original, CLAHE Vessel View, and Grad-CAM Overlay, plus zoom and a category selector. The two photos sit beside each other on wide screens and stack on narrow screens. Grad-CAM already maps back onto the input photo and can report a dominant quadrant relative to the image. The viewer has no arrow, focus ring, or synchronized category detail panel today.
- The app checks both uploaded photos and requires the user to confirm the pairing. It preserves four result states: unsupported image, image quality too low, inconclusive, and research result. The urgent symptom notice and clinician review exports already exist.
- The explanation engine uses a structured vision payload and a curated knowledge base. The public deployment entry point is configured for upload-only use, hides age and recorded sex, and uses the deterministic explanation. The local app supports demo photos and the existing optional analyzer backends. See the [deployment guide](../deployment.md) for the hosting setup.

## Goal

Make it easy to choose a pattern, inspect the corresponding model attribution on either eye, and read the category's educational context without leaving the viewer. Aim for a polished research interface suitable for demonstrations and reviewer feedback. Clinical use and lesion localization are outside this proposal.

## 1. Polish the layout and theme

- Keep the wide layout and refine the header, spacing, and card hierarchy. The header should show the active model version, paired-eye input, and a concise quality status when available. A one-eye display option changes the photo view only. It does not run a single-eye analysis.
- Use the proposed light palette as a starting point: teal `#0F766E`, page background `#F8FAFC`, card surface `#FFFFFF`, and text `#0F172A`. Use dark slate `#0B1220` behind the photos and light captions there. Verify text, controls, focus indicators, and status contrast in the rendered interface.
- Use red for flagged, amber for borderline, slate for not flagged, and teal for the baseline. Always show the status in text. Keep the pair confirmation and urgent symptom notice easy to find. On narrow screens, stack the viewer and its details, with the controls before both.

## 2. Add optional Grad-CAM markers

Propose a small renderer such as `scripts/visual_annotator.py` that accepts an EXIF-oriented photo and its image-aligned attribution map. Reuse the existing category-to-output mapping and crop geometry in `src/inference.py`. Compute focus in the coordinate space of the full oriented photo, then apply the same display crop and zoom to both the photo and the marker.

- **Choose a region.** Use an eroded retinal field mask to exclude the dark background and outer rim from marker placement. An inward margin of roughly 4–6% of the field radius is a starting point to review with examples. Find a coherent high-activation cluster inside the mask. Suppress the marker on diffuse, empty, or near-flat maps, or when the field cannot be mapped reliably.
- **Separate the two settings in the source brief.** Use the top 15% of in-mask activation to seed candidate regions. Use a separate normalized activation slider from 0.50 to 0.90, with a proposed default of 0.70, to adjust the focus outline. These are visualization settings and never change the model's score, cutoff, or band. Confirm the defaults with representative images before implementation is considered complete.
- **Check the edges.** As a starting rule, flag the view if more than 35% of total positive, unmasked attribution falls on the rim or background. Say “Model attribution is concentrated near the image edge.” This measure alone does not identify glare.
- **Return useful metadata.** Include eye side, whether there is a clear peak, normalized image coordinates when available, an image-relative zone, a focus strength measure, and the border warning. Describe zones as “upper left of the photo” or “central image area.” Avoid naming anatomical landmarks unless a separate method verifies them. Compare strength between eyes only if it comes from a common attribution scale. When the maps cannot support a comparison, describe each eye separately.
- **Render four views.** Offer Arrow + Focus Ring, Heatmap + Arrow, Heatmap Only, and Original Photo. Keep the existing CLAHE view available. Put the callout away from the target, keep it inside the photo, and point the arrow to the ring edge so it leaves the target visible. Use Pillow or a headless rendering path. Offer arrow and ring toggles, heatmap opacity from 0 to 0.75 with a 0.40 starting value, and a high-contrast arrow color option. Keep extra controls collapsed by default.

## 3. Synchronize the inspection workspace

Place the pattern and eye view selectors above the photo viewer. Default to the highest-priority flagged finding, then the highest-priority borderline finding, using the current sorting rules. If neither exists, make the photo viewer available and prompt the user to select a category for inspection.

Use a dark image panel with clearly labeled **Left eye** and **Right eye** views. Offer both eyes, left eye only, and right eye only as display choices. Put the category panel beside the photos on desktop and below them on narrow screens. Use one selection for both the viewer and the panel, so the highlighted region, status, and text always refer to the same category.

The category panel should show the existing band, cutoff-relative bar, and plain-text explanation. Its spatial readout should say which area of the image received concentrated attribution, whether it was diffuse, or whether the border warning applies. Use **“Model focus region (influenced this score)”** as the visual label. Keep category education distinct from the spatial readout. Use the existing knowledge base for category descriptions, typical features, and general eye-care information. Explain that the diabetes- and hypertension-associated patterns are retinal observations, and that haze can limit the view. The marker does not show that any listed feature is present.

Below the viewer, retain the seven findings in priority order and keep `N` separate as a research reference. Keep the full technical table in canonical order `N, D, G, C, A, H, M, O`. If coordinates are added to the table, show them only for maps already calculated and label them as image coordinates. Leave other entries blank. Preserve the review export format unless a later task explicitly changes it.

## Boundaries and acceptance checks

- Preserve model weights, score math, cutoffs, calibration, bands, upload limits, pair confirmation, quality checks, abstention, and result states. Keep the public deployment's upload-only and deterministic explanation settings. Never recursively scan `ODIR-5K/`, `preprocessed_images/`, or `.venv/`.
- Describe v1 scores as uncalibrated research scores. Do not label arrows or heatmaps as lesions, report a disease probability, or imply diagnostic clearance. Keep the urgent symptom guidance available in every result state.
- Test the marker with known hotspots, bright border artifacts, flat or zero maps, multiple image sizes, and all rendering modes. Check alignment after zoom and eye switching, and verify that changing categories updates both panels. Check that failed or inconclusive cases still withhold scores and overlays.
- Run the existing display and app-state tests and syntax checks. Preview desktop and narrow layouts with permitted test pairs. If a dependency is added, check both the local `requirements.txt` and the Community Cloud `deploy/requirements.txt`. Verify the hosted app separately from localhost before declaring deployment compatibility.

Suggested implementation order: layout and theme, marker and alignment tests, synchronized selection, then local and hosted verification.
