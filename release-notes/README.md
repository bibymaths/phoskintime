# Release notes

One file per version, named after its tag (`v0.7.0.md`). The release workflow (`.github/workflows/publish.yml`) refuses
to publish a tag without its file, or with a file that still contains `TODO`, and uses the file as the text of the
GitHub release. Numbers in the notes come only from the final verification run of that version.

Write what a user of PhosKinTime needs to know: highlights, anything that changes results or behaviour, upgrade steps
and known limitations. The commit-level history is in [`CHANGELOG.md`](../CHANGELOG.md).

## Preparing a release

1. Set the version in `pixi.toml` (`[workspace] version`), `pyproject.toml` (`[project] version`) and
   `CITATION.cff` (`version`, `date-released`; the owner edits this file), then `pixi run build-zenodo`
   (writes `.zenodo.json` from `CITATION.cff`).
2. Write `release-notes/vX.Y.Z.md`; fill every `TODO`.
3. Label the unreleased commits in the changelog: `git cliff -o CHANGELOG.md --tag vX.Y.Z`.
4. Check: `pixi run check-release vX.Y.Z`, `pixi run -e dev test`, `pixi run -e docs docs-build`; commit.
5. Tag and push the tag (`git tag vX.Y.Z && git push origin vX.Y.Z`). The workflow checks, tests, creates the GitHub
   release (Zenodo archives it and mints the DOI) and publishes the package to PyPI from the `pypi` environment
   (trusted publishing). A version can be uploaded to PyPI only once.
