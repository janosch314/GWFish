# Stored reference values for the test suite

Each JSON file here holds the numbers that a test compares GWFish's current output
against, with the commit and package versions it was generated with.

## Normal use

`pytest` compares and fails if any value moves beyond the test's tolerance. The
failure message lists every stored value, the new value and the relative difference.

## When a physics change or bug fix moves the numbers on purpose

1. Make the code change and confirm it is intended (the failure table shows which
   quantities moved and by how much).
2. Regenerate the stored values:

   ```bash
   pytest tests/ --update-reference
   ```

   The affected tests are reported as skipped with "reference values written to ...".
3. Run `pytest` again; it must pass.
4. Commit the changed JSON files in their own commit, saying which change moved
   the numbers. Reviewers then see the old and new values side by side in the
   pull-request diff.

Numbers printed in docstrings and documentation doctests (for example
`docs/source/tutorials/tutorial_170817.md`) are not covered by this mechanism and
must be updated by hand: `pytest docs/ GWFish/` shows the expected and actual output.

CI never runs with `--update-reference`.
