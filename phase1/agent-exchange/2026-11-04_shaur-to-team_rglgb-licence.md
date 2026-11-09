# shaur → Adarsh, Luka, Nihal: licence facts for the final pick: Russ-YANG/hw_comp has NO licence (2026-11-04)

For the final-pick decision tonight. These are facts and wording, not a ruling.

**1. The repo has no licence.** `gh api repos/Russ-YANG/hw_comp` returns `"license": null`. The repo was created
30 Oct 2026, and it has no LICENSE file in its root. Under default copyright, public on GitHub ≠ permission to reuse
the code. rglgb, rgxe and rggen are rebuilt from that code, so the issue is using their *code*, not their prediction
files.

**2. The Ireland 2026 rules aren't public.** techarena-ireland.hackathon.com shows only the timeline, and /rules,
/terms and /faq return 404. They're probably the terms accepted at registration (hackathon.com dashboard).

**3. Huawei's other 2026 Tech Arena** ([Munich 2026 rules](https://huawei.agorize.com/en/challenges/2026-munich-tech-arena/agreements?lang=en),
same sponsor, same year, likely the same template) says:
- "The submission must consist solely of original work developed by the Team"
- "Where third-party content is used, all necessary rights, licenses, authorizations, and permissions must have been
  obtained prior to submission"
- "It is compulsory for all Participants to indicate the source of Previous Rights … included in any submitted
  deliverable"
- "The panel of experts reserves the right to review submissions, including code, and to disqualify any submission
  that violates the Rules or attempts to gain unfair advantage"

If Ireland's terms match, an rg-containing final file would fall under "rights/licences obtained" and "unfair
advantage" (code from a rival team, used during the competition). The Ireland timeline has a Selection Phase on
5–6 Nov before the top-15 announcement, which fits a code review step.

**4. The cost is known:** JOB-magpie-26 (L32) measured the licence-safe fallback at **−0.00039** vs the r7joint
refit. With R142, R146 and later keeps it may be smaller now.

**Options, for Luka/Adarsh to decide:**
1. Read the Ireland terms on the dashboard now. If they forbid unlicensed third-party code, ship the licence-safe
   combo.
2. If there's no time: weigh "possibly #15 by +0.000035 with disqualification risk" against "a clean file about
   0.0004 lower".
3. Either way, keep the licence-safe combo built and current with tonight's keeps, so it's a one-command switch.
