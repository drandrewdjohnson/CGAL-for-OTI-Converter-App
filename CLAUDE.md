# CGAL for OTI converter — guide for Claude

Python service that builds the denture-base shell offset for the OTI converter.
Platform plan and the rules for working with Andrew: `docs/PLATFORM-PLAN.md` and `CLAUDE.md` in the
`drandrewdjohnson/omnismile-imaging` repository. Andrew is a dentist, not a programmer: plain English,
no diagrams, made-up patient data only.

## Coding rules (adopted 2026-12-10)

Taken from public skill packs (Karpathy-inspired guidelines, Matt Pocock, pstack) and checked first.
Written here in our own words. Do not install those packs.

1. **Change only what the task needs.** Keep the code simple. Do not rewrite or "tidy" nearby code
   that is not part of the task. Remove only what your own change made unused. Mention other problems
   you see; do not fix them unasked.
2. **Bug first, then fix.** Before you fix a bug, write a test that fails because of it (use made-up
   data). Then fix the cause, not the symptom, and show the test now passes.
3. **Explain the number.** Before you report a measured number (fit error, accuracy, thickness, speed),
   check what it really measures and what limits it. Say how it was measured.
4. **Test what the app does,** not how the code is written inside, so tests survive a clean-up.
5. **Leave a handoff note.** At the end of long work, update the Status and Next steps in this file
   (or the project memory) so the next session can continue without asking Andrew again.

When a request can be read two ways, take the most likely reading, say which one you chose, and go on.
Ask first only for steps that cannot be undone.
