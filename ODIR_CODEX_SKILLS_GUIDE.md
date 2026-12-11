# Using ODIR skills in the Codex app

These four project skills are stored in `.agents/skills/` in this repository. Each folder contains a `SKILL.md` with its name, trigger description, and workflow. They guide future coding tasks in this project.

| Skill | Use it for |
| --- | --- |
| `odir-ui-ux` | Streamlit design, accessibility, findings cards, and image controls |
| `odir-dataset-integrity` | Metadata checks, eye laterality, patient splits, and leakage audits |
| `odir-model-evaluation` | Saved results, model compatibility, calibration, and evaluation |
| `odir-ai-assistant` | Ollama/API explanations, grounding, structured output, and fallback |

## Open and select the skills

1. Open or select `C:\Ocular_Disease_recognition` as your project in the Codex app.
2. Start a new conversation in that project so the installed skill list can refresh. If the skills do not appear, restart the app and reopen the same project.
3. Paste one task prompt from this guide. The explicit skill name and its file path let Codex locate the workflow even when the picker differs between app versions.
4. Check the response for the skill being used and the stated task scope. You can ask Codex to read a named `SKILL.md` directly if discovery is unavailable.

Codex can also select a skill when your request matches its description. Keep project-wide instructions in `AGENTS.md`. Keep reusable task procedures in the four skill files. Edit those files when you want to improve how future tasks are handled.

The custom skills require no additional Python packages. Browser automation and Figma are optional tools that require their own installation or connection. This setup creates the four custom skills only.

Official guidance covers local discovery, skill invocation, and the required file format at [Build skills](https://learn.chatgpt.com/docs/build-skills).

## First conversation prompt

Paste this in a new Codex conversation to verify that the project skills can be found.

```text
Work in C:\Ocular_Disease_recognition.
Read AGENTS.md and the four explicitly named files below.
.agents/skills/odir-ui-ux/SKILL.md
.agents/skills/odir-dataset-integrity/SKILL.md
.agents/skills/odir-model-evaluation/SKILL.md
.agents/skills/odir-ai-assistant/SKILL.md

Confirm which skills are available through discovery and which you read directly.
Summarize when to use each in one sentence.
Treat this as a read-only setup check and finish after reporting the result.
Never recursively scan ODIR-5K/, preprocessed_images/, or .venv/.
```

## Design review prompt

Use this when you want to assess the current design before implementing changes.

```text
Use $odir-ui-ux from .agents/skills/odir-ui-ux/SKILL.md.
Review the current Streamlit UI in this repository.
Start with AGENTS.md, app.py, scripts/odir_display.py, and .streamlit/config.toml.
Inspect the existing local preview if browser tools are available.
Assess hierarchy, spacing, readability, accessibility, narrow-screen layout,
and whether the results and Grad-CAM controls are understandable.
Provide the five most useful improvements, linked to actual code or observed UI.
Explain what you visually inspected and what you inferred from code.
This task is a review only. Finish with the proposal before implementation.
Never recursively scan ODIR-5K/, preprocessed_images/, or .venv/.
```

## UI implementation prompt

Use this when you want Codex to make and verify design changes.

```text
Use $odir-ui-ux from .agents/skills/odir-ui-ux/SKILL.md.
Improve the current Streamlit results screen for a clear, professional research demo.
Reuse the existing teal theme and shared ODIR labels.
Improve spacing, typography, findings cards, baseline presentation, and image controls.
Make status text readable and ensure the layout works on narrow screens.
Preserve model scores, cutoffs, band rules, quality gates, urgent guidance,
exports, and exact Grad-CAM category mapping.
Never recursively scan ODIR-5K/, preprocessed_images/, or .venv/.
Briefly state the edits, implement them, and run the relevant existing tests.
If browser tools are available, inspect desktop and narrow layouts using demo photos.
Otherwise verify with AppTest and report the visual checks still pending.
Report changed files, test results, and the local preview URL.
```

## Dataset audit prompt

```text
Use $odir-dataset-integrity from .agents/skills/odir-dataset-integrity/SKILL.md.
Audit the current full_df.csv, patient_manifest.csv, and patient_splits.csv.
Check patient uniqueness, canonical labels, left/right filename consistency,
split exclusivity, per-label support, and whether referenced image files exist.
Resolve images only through exact paths in metadata.
Never recursively scan ODIR-5K/, preprocessed_images/, or .venv/.
Treat this as a read-only audit of the frozen experiment assets.
Report counts, discrepancies, a small example for each issue, and missing prerequisites.
Finish without rebuilding metadata or starting training.
```

## Model progress review prompt

```text
Use $odir-model-evaluation from .agents/skills/odir-model-evaluation/SKILL.md.
Read README.md and the recorded experiment sections of ODIR_PROJECT_GUIDE.md.
Inspect exact named v1/v2 checkpoint and evaluation artifact paths as needed.
Explain which experiment code is implemented, which models have saved artifacts,
which metrics are already measured, and what prerequisites remain for v2.
Distinguish saved results from fresh measurements and code tests from model validation.
Never recursively scan ODIR-5K/, preprocessed_images/, or .venv/.
Treat this as a read-only progress review. Finish without training, recalibrating,
or regenerating evaluation outputs.
```

## AI explanation improvement prompt

```text
Use $odir-ai-assistant from .agents/skills/odir-ai-assistant/SKILL.md.
Review the existing analyzer, clinical knowledge base, output validation, and fallback.
Improve handling of malformed replies, unavailable Ollama, and unsupported claims.
Ground explanations in the structured vision payload and existing source-backed content.
Keep v1 score wording accurate and preserve the vision engine's scores and decisions.
Preserve existing section keys, local operation, export compatibility, and API consent.
Never recursively scan ODIR-5K/, preprocessed_images/, or .venv/.
Use mocked remote calls for tests and avoid sending uploads or patient context externally.
Implement focused fixes where needed and run the analyzer tests.
Report changed files, failure cases verified, and whether any live model was used.
```

## Optional tools

The custom skills work with the current source and test suite. For additional capabilities, ask Codex to install curated skills in a separate task.

```text
Use $skill-installer to install the curated playwright and jupyter-notebook skills.
Report the installation locations and any tool prerequisites still missing.
Keep application code and experiment artifacts unchanged during installation.
```

Use Figma when you have a design file or want a separate design workflow. A Figma skill also needs the relevant connector and account access. A browser skill needs a working browser automation runtime. Installing instructions alone does not establish those connections.

Skills do not automatically run every time. Name the skill that fits the task, then state the deliverable and whether you want a review or implementation. Use the prompts above individually so each task has a clear completion condition.
