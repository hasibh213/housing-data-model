# housing-data-model

Infrastructure-driven mispricing detector for London housing inside the M25 —
tests whether announced transport (Crossrail 2, etc.) is priced into nearby
house prices. v1 shipped four milestones (three interactive maps); v2 rebuilds
it as a spatially-aware valuation model.

Design docs live in `~/.gstack/projects/housing-data-model/` — the current
approved design is the v2 doc (`hasib-main-design-*.md`). Build steps and data
setup are in README.md. The dataset (`data/pp-complete.csv`, ~5.4 GB HM Land
Registry Price Paid Data) is gitignored.

## Skill routing

When the user's request matches an available skill, invoke it via the Skill tool. When in doubt, invoke the skill.

Key routing rules:
- Product ideas/brainstorming → invoke /office-hours
- Strategy/scope → invoke /plan-ceo-review
- Architecture → invoke /plan-eng-review
- Design system/plan review → invoke /design-consultation or /plan-design-review
- Full review pipeline → invoke /autoplan
- Bugs/errors → invoke /investigate
- QA/testing site behavior → invoke /qa or /qa-only
- Code review/diff check → invoke /review
- Visual polish → invoke /design-review
- Ship/deploy/PR → invoke /ship or /land-and-deploy
- Save progress → invoke /context-save
- Resume context → invoke /context-restore
