# Publication readiness

This is a locally prepared research handover, not a published repository. No remote, push, public share or collaborator invitation was performed. Source/aggregate safety evidence is in `verification/PUBLIC_AUDIT.json`; execution evidence is in `verification/`. The private owner appendix is excluded from publication by ignore rules and the explicit publication allowlist.

Research implementation, model inventory, historical/matched result separation, feature contracts, CLI/Python integration, archived-prediction replay and documentation are prepared. Full historical training replay is outside scope; no tuning, training or new comparative experiment was performed. Read `verification/VIDEO_SMOKE.json` for the full video test's actual outcome/limitations.

Remaining owner decisions before public submission:

- Confirm code ownership/contributor/institutional approval and choose the project code license. No license was invented.
- Confirm CCv2 use compliance and checkpoint/normalizer sharing conditions; approve recipients and the private runtime delivery route or a permitted public model release.
- Confirm upstream face-task component terms and required notices for the chosen delivery method.
- Review the clean public allowlist and public audit, and confirm publication authorization. Repository creation/push and collaborator access are separate future actions.
- Teammates must qualify their own target environment and consented webcam recording workflow. Browser/live preprocessing is not automatically equivalent to the frozen offline pipeline.

The owner-only `_private_handover/` includes original model assets and local replay evidence and must stay off GitHub. Do not use `git add -f` or upload the whole staging directory/archive. A source-only public release can describe trained assets as restricted, but must not claim public-clone-only inference or fully independent access until a permitted retrieval route exists.

## Proposed future GitHub steps (not executed)

After the decisions above, use GitHub's [new repository workflow](https://docs.github.com/en/repositories/creating-and-managing-repositories/creating-a-new-repository). Under your personal account create an empty `Visual-Speech-Style-Classification` repository, initially private; do not auto-add README/license/gitignore. Authenticate locally with your own SSH agent or GitHub's browser flow; never send passwords/tokens to a teammate or assistant.

In the clean staging root, review and initialize a fresh history (no historical `.git` is present):

```bash
git init -b main
python3 -B -m tools.audit_public
python3 -B -m tools.stage_public --dry-run
python3 -B -m tools.stage_public
# Inspect the exact staged content, including ignored private bundle exclusion:
git diff --cached --stat
git diff --cached --check
git diff --cached
# Use your approved author identity locally if Git needs one.
git commit -m "Prepare visual speech classification research handover"
git remote add origin git@github.com:YOUR_USERNAME/Visual-Speech-Style-Classification.git
git push -u origin main
```

`stage_public` adds only existing allowlisted files and refuses forbidden private/large file types. Re-run the audit after any license or documentation edit and inspect its report before committing. After the private upload review, the owner can add collaborators under repository Settings → Collaborators and separately authorize any public visibility change. Transfer runtime assets only by the approved mechanism. These commands are proposals, not an instruction already executed on your GitHub account.
