# Repository Guidelines

## Dataset Layout

- `ODIR-5K/ODIR-5K/data.xlsx` holds the original dataset annotations.
- `ODIR-5K/ODIR-5K/Training Images/` and `ODIR-5K/ODIR-5K/Testing Images/` contain the original fundus JPEGs in their supplied splits.
- `preprocessed_images/` contains derived JPEGs. The `filename` column in `full_df.csv` identifies the corresponding image in this directory.
- `full_df.csv` contains patient IDs, eye-specific filenames and diagnostic keywords, label columns, and image references.

## Local Commands and Validation

Use PowerShell from the repository root. The application starts in `app.py`, model and analyzer code live in `src/`, and tests live in `tests/`. See `docs/project-guide.md` for the experiment workflow and `notebooks/odir-workbook.ipynb` for the research workbook. Use the following commands to inspect metadata and find missing preprocessed images.

```powershell
Get-Content -LiteralPath './full_df.csv' -TotalCount 1
Import-Csv -LiteralPath './full_df.csv' | Where-Object {
    -not (Test-Path -LiteralPath (Join-Path './preprocessed_images' $_.filename) -PathType Leaf)
} | Select-Object -ExpandProperty filename
```

The first command prints the CSV header. The second should produce no output. For preprocessing changes, open a sample of affected JPEGs and check that filenames and eye laterality still match the metadata. Check that patient IDs stay within a single split when introducing a new train/validation split.

## File and Data Conventions

Keep the `<id>_left.jpg` and `<id>_right.jpg` naming pattern and preserve CSV column names unless the change includes a schema migration. Resolve local preprocessed images from `filename`. The `filepath` column uses paths from the original dataset environment. Keep derived images separate from the source files. When adding a script, use repository-relative paths and document how to run it.

## Commits and Pull Requests

Use a short, imperative commit subject, such as `Document preprocessed image paths`. In a pull request, summarize the affected files, describe how to reproduce any regenerated outputs, and report the validation results. Link the related issue when one exists.
