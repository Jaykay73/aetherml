## Summary
<!-- Briefly describe what this PR changes and why. -->

Fixes #

## Verification Checklist
- [ ] Ran Python & JVM parity tests (`python -m unittest discover -s tests -v`)
- [ ] Ran Python lint (`ruff check --select E,F,W --ignore E501 aether tests examples`)
- [ ] If `android/` changed: verified Android build & lint (`gradle -p android assembleDebug lintDebug`)
- [ ] If `site/` changed: verified desktop & mobile layout, links, and accessibility
- [ ] If `aether/` CLI or contract changed: checked `site/docs.html` and `aether/android_compatibility.json` parity
