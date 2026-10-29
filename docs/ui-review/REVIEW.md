# UI review — Pixiv 小说推荐报告

**Date:** 2026-10-22 · **Scope:** `core/report.html.j2`, `core/report.mobile.html.j2`,
`core/report.script.j2`, `server.py` (login page), `extension/popup.html`, and the generated
`data/report.html`.

**Interactive prototype:** [`redesign-preview.html`](./redesign-preview.html) — same six real
items, same real scores, toggle between 现状 / 改版后.

---

## 0. Implementation status (2026-10-22)

All items below are implemented; `tests_smoke.py` covers the new behaviour.

| § | Change | Where |
|---|---|---|
| 3.1 | Actions → bottom segmented control | `core/_card.j2`, `core/report.css.j2` |
| 3.2 | Meta tags out of the chip row, collapse to 4 + `+N` | `recommend.to_item` (`tags_content`/`meta_tags`), `_card.j2` |
| 3.3 | Dropped `beat_pct`; tier computed over the displayed set | `recommend.main`, `subscribe.score_and_render_items` |
| 3.4 | Collapse on rate + 6 s undo | `report.script.j2`, `server.py` (`/api/undo`), `db.feedback_snapshot/restore_labels` |
| 4.1 | Tier within `shown` | `recommend.main` |
| 4.2 | Viewport meta on desktop | `core/report.html.j2` |
| 4.3 | 「命中」 chips from model contributions | `features.explain_records`, `recommend.attach_explanations` |
| 4.4 | Contrast tokens (`#5b6673` / `#6b7480`, darkened tier+badge) | `core/report.css.j2` |
| 4.5 | Batch buttons disabled at 0 selected; `alert()` → toast | `report.script.j2` |
| 4.6 | `J/K`, `1-4`, `B`, `X`, `Esc` | `report.script.j2` |
| 4.7 | `role=dialog` / `aria-modal` / focus trap / Esc | templates + script |
| 4.8 | Filter box (title/author/tag, current panel only) | templates + script |
| 4.9 | `系列《《…》》`, 万字 formatting, `beat_pct` | `recommend._fmt_series/_fmt_len` |
| 5.1 | One card macro for both layouts | `core/_card.j2` |
| 5.2 | Dark mode | `core/report.css.j2` |
| 5.3 | `lang="ja"` on Japanese tags | `recommend._is_japanese` |
| 5.4 | Inline favicon + print styles | templates + CSS |
| 5.5 | Consistent heading structure | `.sr-only` h2 in both panels |
| 5.6 | Extension popup switch + connection test | `extension/popup.{html,js}` |

Two things changed beyond the review text: the boost badge became a `★` prefix on the tag chip
(it was one more badge on a card that already had too many), and the review's `+4` tag budget
became `+3` so the row stays single-line on a 390 px phone.

### Follow-up pass (verification + gaps found while testing)

| Fix | Why it was needed |
|---|---|
| `已处理 N / M` counter in the filter bar | A collapsing queue needs a "how much is left" readout; the tab count is static |
| "没有匹配的作品" empty state | Filtering to zero matches left a blank screen that looked broken |
| Dark mode: `.tab.active` / modal primary → dark text | `--accent` is a *light* blue in dark mode, so the inherited `#fff` was 1.9:1 |
| Print: `content-visibility:visible` on cards | `auto` has no viewport to measure in print — cards could render from placeholder heights |
| Collapsed card keeps the title | After three ratings, "撤销" gave no clue which work it would revert |
| `Esc`/outside-click clears the keyboard ring; `Enter` opens the focused work | Two cards could look focused at once; keyboard users had no way to open a work |
| `META_TAGS` gained `中国語`/`简中`/`繁中`/`繁體`/`简体` | Only `中國語` (traditional) was listed, so the common Japanese spelling counted as a *content* tag — in training and in the report |

Verified in a browser: rating → collapse → undo, tag expand, filter (match + empty state),
`J`/`1` keyboard rating, batch enable/disable, progress counter, and a printed PDF
(2 pages, all six works present, action rows absent).

---

## 1. How this was assessed

| Step | What was done |
|---|---|
| Read | All five UI surfaces above; `recommend.py` scoring/tiering; `features.is_content_tag` |
| Render | Real `data/report.html` in headless Chrome at 1280×1500 and 390×844 |
| Measure | Injected probes for card height, section heights, overflow, element counts |
| Count | Tag/badge/tier frequencies parsed from the generated HTML (350 cards) |
| Contrast | WCAG 2.1 relative-luminance ratios computed for the text colours in use |
| Verify | Per-item model explanations actually computed from `model.joblib` (see §4.3) |

Baseline numbers, from the current generated report:

- **350 cards** (50 推荐 + 300 订阅), 595 KB of HTML.
- **512 tag chips** in the 推荐 panel alone — 10.2 per card, **max 30 on one card**.
- **16% of all chips are non-content metadata**: `R-18` (38/50 cards), `中文` (16), `中国语` (7),
  `中國語` (7), `Chinese` (6). These are *already excluded from training* by
  `features.is_content_tag()` — the model ignores them, but the report still renders them.
- **R-18 badge on 76% of cards** — a badge that is nearly constant carries no information.
- **Card height 205–210 px**; 50 cards ≈ 10,500 px ≈ 13 screens at 800 px viewport.
- **Tier degeneration**: 推荐 panel = 43 强推 / 7 可看 / **0 略过**.

---

## 2. What already works — keep these

Being specific about what not to touch:

- **`content-visibility:auto` + `contain-intrinsic-size` on cards.** The right call for 350 cards;
  it keeps the page cheap without a virtual list.
- **Panel-scoped batch selection.** `activePanel()` in `report.script.j2` prevents rating items you
  cannot see — a real correctness win over a naive `querySelectorAll('.selbox')`.
- **Mobile template as a separate layout** with 48 px touch targets, `env(safe-area-inset-bottom)`,
  and a thumb-reachable fixed bar. The two-column desktop layout would not survive a phone.
- **No framework, no CDN.** Works from `file://`, degrades gracefully (buttons no-op, links work).
- **Honest copy.** "🧪 探索位是模型拿不准的中游作品" tells the user what the badge means instead of
  pretending everything is a recommendation.
- **`sendBeacon` for click reporting** before navigation — doesn't block the jump.

---

## 3. P0 — the card is built around the wrong thing

### 3.1 The action column drives card height, and wraps raggedly

`.scorebox` is a fixed **150 px** right column containing the tier pill, the percentile line and
five buttons. At 880 px card width the buttons wrap into **4 rows** (1 / 2 / 1 / 1), producing the
staircase visible on every card:

```
🔖 稍后再看
👍 喜欢   😐 一般
👎 不喜欢
🚫 不感兴趣
```

Measured: the button block alone is **124 px** tall and the whole right column ~**176 px** —
**86% of the 205 px card height** — so the content column is the one left with dead space. Short
items (9k 字, 3 tags) are 205 px tall anyway because the right column sets the floor.

**Fix — move actions to a single bottom row.** The four verdicts are mutually exclusive (the
severity model in `db.record_feedback` is literally "highest wins"), so they should be one
segmented control, not four independent buttons:

```css
.a-actions{display:flex;align-items:center;gap:8px;margin-top:9px;
           padding-top:8px;border-top:1px solid var(--line-2)}
.a-seg{display:flex;flex:1;min-width:0;border:1px solid var(--line);border-radius:9px;overflow:hidden}
.a-seg button{flex:1;min-width:0;border:0;border-right:1px solid var(--line-2);
              background:#fff;padding:5px 4px;font-size:12.5px;color:var(--ink-2);cursor:pointer}
.a-seg button[aria-pressed="true"]{background:var(--accent-soft);color:var(--accent-ink);font-weight:600}
```

Result: action area **124 px → 40 px**, and the card no longer has a ragged right edge.
The segmented control also communicates the semantics the four loose buttons hide: *pick one*.

### 3.2 The tag wall — 16% of the chips are noise

Card 1 renders 30 chips, five of which are the same fact spelled five ways:

```
R-18  中文  中国语  Chinese  中國語  中国語   ← 6 chips, 0 information
```

`features.is_content_tag()` already knows these are metadata (language, length, originality,
age rating). The training path filters them; the render path doesn't. Two consequences: cards grow
to 2–3 tag lines, and the genuinely informative tags (the ones the model actually used) are buried
among them.

**Fix:** filter at render time, collapse the rest.

```python
# recommend.py / to_item()
from core import features
it["tags_content"] = [t for t in tags if features.is_content_tag(t)]
it["meta_flags"] = {
    "r18": bool(rec["r18"]),
    "lang": next((t for t in tags if t in ("中文", "中国语", "中國語", "中国語", "Chinese")), ""),
}
```

```jinja
<div class="a-tags">
  {% for t in it.tags_content[:4] %}<span class="a-tag">{{ t }}</span>{% endfor %}
  {% if it.tags_content|length > 4 %}
  <button type="button" class="a-more" data-more>+{{ it.tags_content|length - 4 }}</button>
  <span class="a-tags-rest" hidden>
    {% for t in it.tags_content[4:] %}<span class="a-tag">{{ t }}</span>{% endfor %}
  </span>
  {% endif %}
</div>
```

`R-18` moves into the metadata line (`作者 · 系列《…》 · R-18 · 1.8 万字 · ♥ 1076 · 👁 1.0 万`) as a
red word rather than a coloured badge — it is a constraint, not an achievement.

### 3.3 "优于本次 100% 候选" contradicts the rank number

The rank column is a *display position* produced by MMR diversity reordering
(`apply_diversity`), while `beat_pct` is a *score percentile* over the candidate pool. They are not
the same ordering, so the page can say:

```
2  换身玉佩…           优于本次 100% 候选
3  内心反差巨大的…      优于本次 100% 候选
4  挑衅指挥官前辈…      优于本次 100% 候选
```

Three different ranks, all "better than 100%". The percentile is also computed with ties counted as
not-better, so a large tie block at the top yields 100% for many rows.

**Fix:** drop the sentence, keep the tier — and compute the tier **within the displayed set**, not
the whole pool (see §4.1). If you want to keep an ordering cue, show it once in the header
("按分数排序，已做多样性重排"), not per card.

### 3.4 Feedback is destructive and has no undo

`db.record_feedback` is monotonic by design: 👍 overwrites everything, 👎 cannot be weakened by 🚫
or 😐. Combined with one-click buttons in a 4-row stack, a misclick permanently writes a strong
negative sample into the training set — and the card just sits there, giving no confirmation beyond
a button colour change.

**Fix:** collapse the card on rating, show a 6-second undo.

```js
function rate(card, v){
  card.dataset.done = v;
  card.classList.add('done');           // CSS hides .a-top/.a-tags/.a-actions, shows .a-done
  toast('已记录「' + VERDICT[v] + '」', function(){ /* POST /api/undo */ });
}
```

Server side, a bounded undo stack is enough (no schema change):

```python
import collections
_undo = collections.deque(maxlen=200)      # token -> (novel_id, prev_label, prev_source)

# in do_POST, before record_feedback:
prev = conn.execute("SELECT label, label_source FROM novels WHERE novel_id=?", (nid,)).fetchone()
res = db.record_feedback(conn, nid, verdict)
token = secrets.token_urlsafe(8)
_undo.append((token, nid, prev[0] if prev else None, prev[1] if prev else None))
self._json({"ok": True, "undo": token, **res})

# POST /api/undo  {"token": ...}
elif u.path == "/api/undo":
    token = body.get("token")
    for t, nid, label, source in list(_undo):
        if t == token:
            conn.execute("UPDATE novels SET label=?, label_source=? WHERE novel_id=?",
                         (label, source, nid))
            conn.commit()
            _undo.remove((t, nid, label, source))
            self._json({"ok": True}); return
    self._json({"error": "撤销已过期"}, 410)
```

Process-scoped, which is fine: the undo window is 6 seconds and the server is single-user.

---

## 4. P1 — information architecture

### 4.1 The tier scale is degenerate where it matters

`tier_for()` ranks each item against the **whole candidate pool** (≈350), but the 推荐 panel only
shows the top 50 — so 86% of the panel is 强推 and 略过 never appears. In the 订阅 panel, where
`max_items: 300` ≈ the pool size, the distribution is healthy (60 / 90 / 150). The label is
therefore meaningful in one panel and meaningless in the other.

**Fix:** compute the tier over `shown`, not `pool`:

```python
shown_scores = sorted((i["score"] for i in shown), reverse=True)
for rank, it in enumerate(shown, 1):
    it["tier"] = tier_for(it["score"], shown_scores)
```

Now the panel always has a real top-20% / next-30% / rest split, and the tier means "where this
sits in the list I'm looking at" — which is what a reader assumes it means.

### 4.2 Desktop template has no viewport meta

`report.html.j2` has `<meta charset>` only. With `output.listen: "lan"`, typing the LAN root URL
into a phone gives the 980 px-shrunk desktop layout; only `/m` is mobile-ready. Add:

```html
<meta name="viewport" content="width=device-width, initial-scale=1">
```

It costs nothing on desktop and makes the root URL usable on a phone.

### 4.3 No answer to "why is this recommended to me?"

The card shows score tier, bookmarks, views, and 10 tags — none of which says *why*. Meanwhile the
model is a **linear** taste tower, so the answer is already computable per item. Verified against
`data/model.joblib` (12 lines, no retraining, one `prep.transform()` per item):

```python
# core/features.py
def explain_item(scorer, row_frame, rows, top_k=3):
    """单条作品的 top-k 正向特征贡献（仅线性塔可用）。"""
    prep = scorer.taste_pipeline.named_steps["prep"]
    clf = scorer.taste_pipeline.named_steps["clf"]
    names = _feature_names(prep, rows)
    if len(names) != len(clf.coef_[0]):
        return []
    v = prep.transform(row_frame)
    contrib = np.asarray(v.todense()).ravel() * clf.coef_[0]
    idx = np.argsort(-contrib)[: top_k * 3]
    return [(names[i], float(contrib[i])) for i in idx
            if contrib[i] > 0 and names[i].startswith("标签:")][:top_k]
```

Real output on six live items:

| 作品 | top-3 正贡献标签 |
|---|---|
| 清冷千金的母畜指南4 | 爆乳 · 即堕 · 内射 |
| 换身玉佩…交换身体 | 立場逆転 · 换身 · TSF |
| 《人偶女仆》第一章 | 乳胶 · 多层 · 汗だく |
| 只因那颗为你而跳动的心 | TSF · 魔物娘 · 魅魔 |

Render these as the first chips, with a `命中` label, then a divider, then the remaining tags.
That single row replaces both the tag wall's information value and the meaningless percentile:

```
命中  爆乳  即堕  内射 │ 户外  露出  反差  +19
```

This is the highest-value change in the whole review: it turns 50 unexplained cards into 50
falsifiable claims, which is exactly what makes the 👍/👎 loop worth doing.

### 4.4 Contrast failures

Computed against `#fff`; WCAG AA needs 4.5:1 for body text, 3:1 for ≥18.66 px bold.

| Selector | Colour | Ratio | Used for | Verdict |
|---|---|---|---|---|
| `.pct` | `#98a1ad` | **2.61** | 11 px "优于本次…" | fails |
| `.rank` | `#98a1ad` | **2.61** | 18 px bold number | fails (below the 18.66 px bold threshold) |
| `.stats` | `#888` | **3.54** | 12 px 字数/收藏/浏览 | fails |
| `footer` | `#999` | **2.85** | 12 px | fails |
| `.badge.boost` | `#b8860b` on `#fff7e0` | **3.04** | 11 px ★ 高价值 | fails |
| `.tier.t3` | `#1a8837` on `#e6f5e9` | **4.03** | 14 px bold 强推 | fails (needs 4.5 at 14 px) |
| `.title a` | `#1a73e8` | 4.51 | 16 px | passes (barely) |
| `.tag` | `#444455` on `#eef1f6` | 8.42 | 12 px | passes |
| `.by` | `#666` | 5.74 | 13 px | passes |

**Fix:** one muted colour at 4.6:1+ (`#5b6673` = 5.84, `#6b7480` = 4.74) for all secondary text,
instead of four unrelated greys that all fail. Darken the tier/badge foregrounds one step
(`#0f7b3f` on `#e7f6ec` = 4.79, `#8a6a10` on `#fdf4dc` = 4.61). This also removes the current
inconsistency where `.by`, `.stats`, `.pct` and `footer` use four different greys for the same
visual role.

### 4.5 Batch bar is always armed; every error is `alert()`

- With 0 selected, the four batch buttons are still enabled and respond with `alert('请先勾选作品')`.
  Disable them until `updateSelCount()` sees ≥1, and put the count in the disabled reason.
- Every failure path uses `alert()` — blocking, unstyled, and on iOS it steals the top of the
  screen. The prototype replaces it with a bottom toast that also carries the undo affordance.

### 4.6 No keyboard path

Processing 50 cards means 50 × (scroll + aim + click). Standard list-review keys would cut this
by more than half, and cost ~25 lines in `report.script.j2`:

| Key | Action |
|---|---|
| `j` / `k` | next / previous card (move focus ring, `scrollIntoView({block:"nearest"})`) |
| `1`–`4` | 喜欢 / 一般 / 不喜欢 / 不感兴趣 |
| `b` | 稍后再看 |
| `x` | toggle selection |

### 4.7 Modal accessibility

`#tagmodal` has no `role="dialog"`, no `aria-modal`, no focus trap, and no Esc handler (only ✕ and
backdrop click). Keyboard users can tab into the page behind it. Minimum fix:

```js
m.setAttribute('role','dialog'); m.setAttribute('aria-modal','true');
document.addEventListener('keydown', e => { if (e.key === 'Escape') closeTagModal(); });
```

Also: every `.selbox` has no accessible name (`aria-label="选择《title》"`), and the verdict buttons
never set `aria-pressed`, so the "already rated" state is colour-only.

### 4.8 No way to find anything among 350 items

Two panels, 350 cards, no filter, no sort, no search. If you want "the long ones", "that author",
or "everything tagged 催眠", you scroll. A single filter row (tier chips + tag/author text input +
min-length) over already-rendered DOM is enough — no server work, and `content-visibility` keeps it
cheap:

```js
function applyFilter(q){
  document.querySelectorAll('.panel.active .card').forEach(function(c){
    c.hidden = q && c.textContent.indexOf(q) < 0;
  });
}
```

### 4.9 Text-level defects

- **`系列《《…》》`** — `series_title` sometimes already contains the book-title brackets
  (`《人偶女仆》`), and both templates wrap it again: `系列《{{ it.series_title }}》`. The current
  report has **8 such occurrences**. Fix in the template:

  ```jinja
  {% set st = it.series_title %}
  系列{{ st if st[0] in '《（(' else '《' ~ st ~ '》' }}
  ```
- **`{{ it.text_length }} 字`** renders `17803 字` while every other number on the card is
  abbreviated (`♥ 1076`, `👁 1.0 万`). Either abbreviate all (`1.8 万字`) or none.
- **`优于本次 {{ it.beat_pct }}% 候选`** — see §3.3; `beat_pct` is also `0` when the pool is empty,
  which would render "优于本次 0% 候选".

---

## 5. P2 — maintainability and polish

1. **Four copies of the card markup.** Desktop × {推荐, 订阅} + mobile × {推荐, 订阅} = 4 near-identical
   blocks across two files; the 订阅 variant has already drifted (shorter button labels, no source
   badge). Extract one macro:

   ```jinja
   {# core/_card.j2 #}
   {% macro card(it, mode) %}
   <article class="card">…</article>
   {% endmacro %}
   ```
   Then `{% from "_card.j2" import card %}` in both templates. Any card change is currently a
   4-place edit with 4 chances to miss one.

2. **No dark mode.** The report is read at night; `prefers-color-scheme` + the existing token set
   (already CSS variables in the prototype) covers it in ~30 lines.

3. **Japanese tags in a Chinese font stack.** `lang="zh"` applies to tags like `入れ替わり`,
   `立場逆転`, which then render with Chinese glyph variants. `<span lang="ja">` on tags detected as
   Japanese gives correct shapes for free.

4. **No favicon / no print styles.** `/favicon.ico` 404s on every load; a `@media print` block that
   hides the action rows would make "print the shortlist" work.

5. **Inconsistent heading structure.** `<h2 class="sub">📬 订阅标签新作` only exists when there are
   no recommendations; otherwise the panel title is the tab label. Screen readers get different
   outlines depending on data.

6. **Extension popup**: a bare checkbox instead of a switch, and no "测试连接" button — the user
   cannot tell whether the password is right until an impression silently fails.

---

## 6. Measured effect of the proposal

Same six real items, same scores, rendered at 880 px:

| Metric | 现状 | 改版后 | Δ |
|---|---|---|---|
| 单卡高度 | 210 px | 150 px | **−29%** |
| 首屏可见（800 px） | 3 部 | 5 部 | **+67%** |
| 可见标签 chip / 卡 | 13.0 | 5.0 | **−62%** |
| 操作区高度 | 124 px | 40 px | **−68%** |
| 操作按钮行数 | 4（1/2/1/1） | 1 | — |
| 卡片内可解释信息 | 0 | 3 个命中标签 | — |

(13.0 is the six-card sample; the 50-card panel average is 10.2 — the sample is deliberately
tag-heavy.)

---

## 7. Suggested order of work

| Step | Change | Effort | Why first |
|---|---|---|---|
| 1 | Meta viewport + contrast tokens + `aria-label`/`aria-pressed` | ~1 h | Cheapest, zero design risk |
| 2 | Tag filtering (`is_content_tag`) + collapse to 4 | ~2 h | Biggest visual win per line of code |
| 3 | Actions to bottom segmented row | ~3 h | Removes the ragged layout, −29% height |
| 4 | `explain_item()` + 命中 chips | ~4 h | Turns the report from a list into a decision aid |
| 5 | Collapse-on-rate + undo endpoint | ~4 h | Protects the training data from misclicks |
| 6 | Tier within `shown`; drop the percentile sentence | ~30 min | Fixes a visible contradiction |
| 7 | Jinja macro extraction | ~3 h | Do it before the card grows more variants |
| 8 | Keyboard + filter row + toast | ~5 h | Workflow speed for the 50-card batch |

Steps 1–3 are independent and low-risk; step 4 is the one that changes what the product *is*.

---

## 8. Reproduction

```bash
# card/tag/badge/tier statistics
python - <<'PY'
import re, collections
from core import features
h = open('data/report.html', encoding='utf-8').read()
rec = h.split('id="panel-rec"')[1].split('id="panel-sub"')[0]
cards = rec.split('<div class="card">')[1:]
tags = [t.strip() for c in cards for t in re.findall(r'<span class="tag[^"]*">(.*?)</span>', c)]
print('cards', len(cards), 'chips', len(tags), 'avg', round(len(tags)/len(cards), 1))
print('non-content share', round(100*sum(not features.is_content_tag(t) for t in tags)/len(tags), 1), '%')
PY
```

The prototype measures itself: it renders both variants off-screen at the same width and prints the
real deltas in the header, so the numbers above cannot drift from the design.
