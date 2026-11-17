# Handoff: build the "Huawei Tech Arena 2026" recap page on anishachar.com

You are building a new page on my personal website, **https://anishachar.com**. It is a visual, interactive recap of my team's run at the Huawei Ireland Tech Arena 2026, where we finished **2nd**. I'm Anish Achar.

**The single most important instruction:** this must NOT be a wall of text. Think "interactive case study", not "blog post". Every section leads with a visual: a chart, a diagram, an animation, a timeline, photos or slides. Text is short, supporting copy: one or two sentences per block, and never more than about 60 words in a row. A visitor who only scrolls and looks at the visuals should still understand the whole story.

Follow the steps in order. Don't skip step 1.

---

## Step 1. Study my site before you design anything

1. Open https://anishachar.com (or the site's source repo, if you've been given it). Write down:
   - **The stack:** Next.js, React, Astro, Framer, Webflow, plain HTML, etc. Check `package.json`, framework config files and the page source.
   - **The design system:** colours (copy the exact hex values or CSS variables), fonts and their weights, type scale, spacing, border radius, shadows, button and link styles, dark/light mode handling, and how the nav and footer behave.
   - **How projects or experiences are shown now:** their URL pattern (e.g. `/projects/<slug>`), the card layout on the index page, and the fields each entry has (title, date, tags, cover image, links).
   - **Any existing animation style:** how sections fade or scroll in, hover states, and whether the site already uses an animation or chart library.
2. Before writing code, reply with a short plan:
   - the stack you found;
   - the design tokens you'll reuse;
   - the route you'll use. Default: match the existing pattern, e.g. `/projects/huawei-tech-arena-2026`; otherwise use `/tech-arena-2026`;
   - the libraries you'll add, if any.
   Keep new dependencies to a minimum.
3. **Match my site exactly.** The new page should look as if it was always part of the site: same fonts, colours, spacing and components. Introduce new colours only where the existing palette can't express a chart series, and derive them from the existing accent colour.
   - **Exception:** the competition deck was dark violet (`#27173A` background, `#AE77D6` purple, `#76F3FB` cyan). Use those colours **only inside the embedded slides**, never as the page theme.

---

## Step 2. Page structure, section by section

Build these sections in this order. Each one names the visual to build, the copy to use (edit it lightly to fit my site's voice), and the data.

### 0. Hero
- **Visual:** a large "2nd place" headline with an animated score counter that ticks through our four round scores: 27.17 → 48.53 → 52.96 → **[CONFIRM: 73.02]**. Use the event or team photo as the background or side image if I've supplied one.
- **Eyebrow:** `Huawei Ireland Tech Arena 2026 · Dublin · 14–15 Nov`
- **Headline:** `2nd place. And the best model didn't win.`
- **Subhead (one line):** `Seven first-year students, two phases, four live rounds, and one lesson: predicting clicks isn't the same as winning them.`
- **Stat strip** (4 tiles, numbers count up on scroll): `7 students` · `2 phases` · `4 live rounds` · `2nd place`.
- **Buttons:** "See the journey" scrolls to section 2; "See the pitch" scrolls to section 6.

### 1. The game, in 20 seconds (interactive explainer)
- **Visual:** an animated diagram.
  1. One user avatar sits in the middle, with about 15 agent "cards" around it (ours highlighted in my accent colour).
  2. Each agent slides one item tile in. The tiles merge into a single "slate".
  3. The user picks one, or picks nothing (show a "no click" state too).
  4. If two agents offer the same item, both light up as winners. Label it "duplicates both get credit".
- **Controls:** a "Play" button and a "Next round" button that re-runs the animation with a different outcome. Respect `prefers-reduced-motion`: show a static three-step diagram instead.
- **Copy (three captions under the steps):**
  1. `Every team's AI agent offers one item to the same user.`
  2. `All offers land on one slate. The user picks one, or nothing.`
  3. `Our score: how often they picked ours. Each round had to finish in 240 seconds, and one invalid answer could zero it.`

### 2. The journey (the centrepiece: an interactive timeline)
- **Visual:** a horizontal timeline on desktop, vertical on mobile, with 5 nodes: **Phase 1**, **Round 1**, **Round 2**, **Round 3**, **Round 4**.
  - Each node has an icon in a hexagon badge, the same motif as our deck: Phase 1 = target, Round 1 = brain, Round 2 = repeat arrows, Round 3 = flask, Round 4 = lock.
  - Clicking or tapping a node expands a card with four labelled fields: **Decision**, **What the data said**, **Score**, **Lesson**.
  - The first node is open by default. Allow keyboard navigation with the arrow keys, and give every node an accessible label.
- **Card content:**

| Node | Decision | What the data said | Score | Lesson |
|---|---|---|---|---|
| Phase 1 (online, Oct–Nov 2026) | Predict whether a user clicks an item. We reverse-engineered the simulator: users and items as 8-dimensional "taste" vectors, a bonus for re-clicks, and a "click nothing" option. | Our model (SVD taste features + LightGBM) climbed to 17th of about 48 on the public board, then moved into the top 15 when the private scores were revealed. | Top 15 → qualified for the final | Understand how the users behave before you model them. |
| Round 1 | Bring our Phase 1 model, cut down to fit the time limit. | About 62% of slates were won by an item the user had **already clicked before**. A simple "offer their last click" rule would have matched the leader. | 27.17 · 8th (leader ≈ 38) | We were predicting taste. Users wanted their old favourites. |
| Round 2 | Switch to a rule: re-offer each user's most-clicked past item. | Shown again, a user's last click was re-clicked **11.2%** of the time, against **2.9%** for any other item on the slate. | 48.53 | Two parts of this build cost us points (see section 5). |
| Round 3 | Test whether a model should come back. It didn't: the rule beat the organisers' sequence model by 3–6×. We kept the rule and fixed round 2's mistakes. | 12 of the 15 teams finished within 1.8 points of each other. | 52.96 | When everyone finds the same trick, details decide it. |
| Round 4 | Score every past click: more clicks counts for an item, each time it was shown and ignored counts against it, and older clicks count for less. | On earlier results this beat "last click" by about +8.9 points, and three teammates checked it independently. | [CONFIRM: 73.02] | Lock in, don't gamble: rounds were averaged. |

### 3. Our scores, round by round (chart)
- **Visual:** a line or step chart of our four round scores, with points labelled.
  - Draw a dashed horizontal marker for the round-1 leader at ≈38 on round 1 only.
  - Draw a shaded band on round 3 for "12 of 15 teams were here" (51.9–53.7).
  - Animate the line drawing in on scroll.
- **Under the chart, one line:** `From 8th in round 1 to 2nd overall. Every jump came from reading the previous round's results.`
- Include an accessible data table, visually hidden or in a collapsible "View data" toggle.

### 4. The insight: why repeats win (3 small charts in a row, stacked on mobile)
- **Section headline:** `The gain was in the users' history, not in a fancier model.`
- **Chart A, "Where clicks went":** 100% stacked horizontal bars for rounds 1–3. Segments: "Their most recent past click", "Another past click", "A new item". The key callout reads `Past clicks: 62% → 78% → 90%`.
- **Chart B, "Shown again, clicked again":** two big bars or a two-tone comparison: 11.2% (their last click, shown again) against 2.9% (any other item on that slate). Callout: `About 4× more likely`.
- **Chart C, "Rule vs model":** horizontal bars ranking accuracy (AUC, where 0.5 = random) on round-4 data: Item click rate 0.564, Last click 0.752, Trained LightGBM 0.789, **Our simple rule 0.796** (highlighted). Callout: `A trained model learned nothing extra.`
- **Optional fourth tile, "The control":** a before/after tile: `Shuffle users' histories → the rule's gain goes from +8.9 to −0.3.` Explain it in one line: `Give everyone a stranger's history and the advantage disappears. The signal really is personal history.`
- **Optional fifth tile, "Rule vs the organisers' sequence model":** grouped bars. Round 1: rule 35.72 vs model 12.85. Round 2: rule 51.21 vs model 8.74.

### 5. The mistakes we owned (3 cards)
- **Visual:** three cards, each with a warning-style icon, a one-line title, a one-line "what happened" and a small number badge.
  1. **"Popular" isn't the same as "high click rate".** We ranked new users' items by a smoothed click rate built on thin data; the plain most-clicked item did better. Fixed in round 3.
  2. **A simulator idea that failed in reality.** A "rival switch" that copied likely rival offers won in our own simulation but lost 12.9 points on the 1,282 slates where it changed our pick in real round-2 results. Dropped in round 3.
  3. **Two scoreboards.** Our offline replay and the official leaderboard measured slightly different things, so we learned to compare like with like.
- **Copy above the cards:** `We tested everything, but not everything we tested held up. Here's what didn't, and what we changed.`

### 6. The pitch (interactive slide viewer)
- **Visual:** a slide carousel or viewer for the deck images I supply (`/public/tech-arena/slides/slide-01.png` … `slide-NN.png`).
  - Show the slide large, with a strip of thumbnails underneath. Navigation: arrow keys, swipe on mobile, and dots.
  - Each slide has a short caption naming the speaker (Anish, Shaurya or Adarsh) and its point in one line.
- **Speaker split visual:** a single horizontal 10-minute bar split into three coloured segments labelled with each presenter's photo and role:
  - **Anish: story and hosting.** Opening, the round-1 setback, round 4, the close and Q&A.
  - **Shaurya: the maths.** The click model and why repeats win.
  - **Adarsh: the build and the evidence.** The rule, the tests and the results.
  - [CONFIRM the exact timings from the final deck; roughly 3 / 2.5 / 4.5 minutes.]
- **Copy (short):** `10 minutes, 3 presenters, almost no words on the slides: we wanted to tell it, not read it. We structured it as "four rounds, four decisions", and the final numbers went in during the one-hour gap between the last round and the presentations.`
- **Pull quote, styled large:** `"The biggest gain didn't come from a smarter model. It came from reading the data, round after round."`

### 7. How seven people (and some AI) worked without chaos (diagram)
- **Visual:** a horizontal flow diagram (vertical on mobile) with icons: **Idea** → **Claim it** (shared log) → **Pre-register the test** (write the bar first) → **Run it** → **Someone else reproduces it** → **Ship** (or **Kill**).
  - Add a small "moon" branch off "Run it" labelled `Overnight: AI agents search for improvements while we sleep, and we review in the morning.`
- **Stat tiles** (count up): `272 claims logged in two days` · `115 ideas finished` · `33 ideas killed`.
- **Copy:** `Each of us worked with AI coding assistants. A shared claims log meant nobody built the same thing twice, and nothing shipped until a teammate had reproduced it. Humans made every submission; the agents only worked on our laptops.`
- **My part (small highlighted box):** `I coordinated one of the overnight AI-agent runs, which found two improvements worth about +5.3 and +3.6 points on round 2's data. I also led the pitch deck and the storytelling.`

### 8. The team (photo grid)
- **Visual:** 7 circular photos with names and our fun team roles, using hover/tap flip cards or simple captions:
  - Adarsh Arun, CEO
  - Luka Cvetkovic, CTO
  - Nihal Reddy Mala, Trouble Maker
  - Mithil Mudholkar, Boost Officer
  - Tanmai Hanumanthu, 50-50
  - Shaurya Kapoor, Group Stress Reliever
  - Anish Achar, Lead Presenter & Chief Recommendation Architect
- Highlight the three presenters with an accent ring (as in the deck).
- [CONFIRM that every teammate is happy to have their name and photo on the site. Link to their LinkedIn or sites only if they give them.]

### 9. Dublin, in photos (gallery)
- **Visual:** a masonry or justified gallery of event photos with a lightbox. Lazy-load the images. Use 6–12 photos from `/public/tech-arena/photos/`.
- One caption per photo; Anish will supply them, or leave them as short placeholders.

### 10. What I'm taking away (3–4 cards with icons)
1. `Understand the users before you model them.`
2. `Test ideas on real data, not just your own simulator.`
3. `Simple and measured beats clever and untested.`
4. `Write the bar down before you look at the results.`

Then a **"Next time" line:** `Model the rival teams directly, and get simulator ideas onto real data sooner.`

### 11. Thanks and footer
- One line thanking the teammates, Huawei Ireland and the organisers.
- A "Back to projects" link and my site's usual footer/contact component.

---

## Step 3. Data (use exactly these numbers; put them in one data file)

Create `tech-arena-2026.data.(ts|json)` (whatever fits the stack) and drive every chart from it:

```json
{
  "rounds": [
    {"round": 1, "score": 27.17, "place": "8th", "leader": 38.05},
    {"round": 2, "score": 48.53},
    {"round": 3, "score": 52.96, "fieldBand": [51.9, 53.7], "teamsInBand": 12, "teams": 15},
    {"round": 4, "score": 73.02, "confirm": true}
  ],
  "finalPlace": "2nd",
  "clickShare": [
    {"round": 1, "mostRecentPast": 30, "otherPast": 32, "newItem": 38},
    {"round": 2, "mostRecentPast": 32, "otherPast": 46, "newItem": 22},
    {"round": 3, "mostRecentPast": 42, "otherPast": 48, "newItem": 10}
  ],
  "reclick": {"lastClickShownAgain": 11.2, "otherItemOnSlate": 2.9},
  "auc": [
    {"method": "Item click rate", "value": 0.564},
    {"method": "Last click", "value": 0.752},
    {"method": "Trained LightGBM", "value": 0.789},
    {"method": "Our simple rule", "value": 0.796, "highlight": true}
  ],
  "ruleVsSequenceModel": [
    {"round": 1, "rule": 35.72, "sequenceModel": 12.85},
    {"round": 2, "rule": 51.21, "sequenceModel": 8.74}
  ],
  "shuffleControl": {"realHistory": 8.9, "shuffledHistory": -0.3},
  "process": {"claims": 272, "finished": 115, "killed": 33},
  "overnightGains": [5.3, 3.6],
  "rivalSwitch": {"pointsLost": 12.9, "slatesChanged": 1282}
}
```

Every chart must have: a title, labelled axes or values (no unlabelled bars), a caption saying what the number means in plain English, and a "View data" table for screen readers.

---

## Step 4. Assets Anish will supply (create the folders and use placeholders until then)
- `/public/tech-arena/hero.jpg`: a team photo on stage or with the award.
- `/public/tech-arena/team/<firstname>.jpg`: 7 square headshots.
- `/public/tech-arena/slides/slide-01.png …`: the deck exported as 16:9 PNG at 1920×1080.
- `/public/tech-arena/photos/*.jpg`: 6–12 event photos.
- `/public/tech-arena/og.png`: a 1200×630 social preview image. Generate one from the hero section if none is supplied.

Convert all images to WebP/AVIF with width variants, set explicit `width`/`height`, and lazy-load everything below the fold.

---

## Step 5. Technical requirements
- **Responsive:** perfect at 360 px, 768 px, 1280 px and 1920 px. No horizontal scrolling. Timelines and flows switch to vertical on mobile.
- **Motion:** subtle scroll-in reveals in the site's existing style. Every animation respects `prefers-reduced-motion` (show the end state instead). Nothing important is hidden until an animation fires.
- **Charts:** reuse the site's chart library if it has one. Otherwise use lightweight inline SVG or a small library (e.g. Recharts for React). Keep the page's JavaScript lean.
- **Accessibility:** semantic headings (one `h1`); keyboard-operable timeline, carousel and gallery; visible focus states; alt text on every image; colour contrast of AA or better; charts that don't rely on colour alone (add labels or patterns).
- **Theme:** if the site has dark mode, every new component works in both themes.
- **SEO:** title `Huawei Tech Arena 2026: 2nd place | Anish Achar`; a meta description of 150–160 characters summarising the story; Open Graph and Twitter tags using `og.png`; and a canonical URL.
- **Performance:** Lighthouse 90+ on mobile for Performance, Accessibility and Best Practices.
- **Index page:** add a card for this page to my projects or experience list, matching the existing cards. Use the title "Huawei Tech Arena 2026: 2nd place", the tags `Recommender systems` · `Competition` · `Team of 7`, and the date Nov 2026.

---

## Step 6. Don't include
- Any link to our team's private GitHub repo, any of our code, or the organisers' data files.
- Other teams' names or individual scores. "The leader" with a score is fine.
- Competition infrastructure details (machines, logins, submission files) or anyone's email address.
- Invented numbers. If a value is missing, leave a visible `[TODO]` and list it in your final message.

---

## Step 7. Before you finish
1. Run the site locally. Check every section at 360 px and 1280 px, in light and dark mode, with reduced motion on.
2. Send me screenshots of the full page at desktop and mobile widths.
3. List everything still marked `[CONFIRM]` or `[TODO]`.
4. **Don't deploy or push to production until I say so.** Open a branch or pull request, or give me a preview link.

### Items still to confirm (Anish)
- Round 4 score (73.02) and what exactly the 2nd place was for (overall, pitch, or both), plus any prize.
- Speaker timings in the pitch.
- Teammates' consent for names and photos.
- University name(s), if they should appear.
