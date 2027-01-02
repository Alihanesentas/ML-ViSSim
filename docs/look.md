# The look

[Back to the start](../README.md) · [Development](development.md)

How every page of ML-ViSSim looks, and with which shared parts it is made. The cost surface
(`index.html?alone`) and the regression lab (`lab.html?page=curves&alone`) are the reference: a new or changed page
should look as if it stood beside them.

In one sentence: an instrument in a laboratory, with figures as in a journal. Neutral grey panels, thin lines, and colour only where a
number was calculated.

## Rules

1. **Colour belongs to data.** Panels, keys, tabs and links are grey. The redshift spectrum stands for a calculated value, red for the
   highest and violet for the lowest, and `--run-1` to `--run-6` tell runs apart. No accent colour for the page itself, and no gradient as decoration.
2. **The greys are neutral.** No slate, blue, teal or warm charcoal in the dark look.
3. **Two typefaces.** STIX Two (`var(--large)`) sets what a paper would set: titles, formulas, axis names, captions. Barlow sets controls and
   numbers. Digits that are compared are `tabular-nums`. Code has the monospace of the system.
4. **Panels touch.** They are parted by a seam of 2 px (`--seam`), not by cards, shadows, gaps or round corners (`--round` is 0).
   No lines or bands across the top of a page.
5. **Settings stand on thin lines** in the dark look: the name at the left, the number at the right, the slider as a 2 px line below. Play is grey too.
6. **Numbers that belong together are a table:** a `dl` in a panel, with a hairline below every row.
7. **Both looks count.** Every page is checked in the dark and in the light look.
8. **Words are those of the literature:** iterate, trajectory, gap to the minimum, validation loss. No slogans on controls,
   no count of the simulations, and nothing that starts by itself to explain.
9. **A dashed ink line is the model of the lab.** In a simulation the colours belong to its own methods, and `js/core/mine.js` draws the model
   that somebody has written beside them: dashes of 9 with gaps of 6, in `--ink`, with a rim in the colour of the stage.

## Colours

They are defined at the top of `frontend/css/look.css`, which is loaded after the other shared files. Use the names, never the values.

| Name | Dark | Light | For |
| --- | --- | --- | --- |
| `--stage`, `--rim` | `#131313` | `#ffffff` | the ground of a picture |
| `--band` | `#181818` | `#d3dbdc` | the empty bar, tabs that are not open |
| `--page` | `#1b1b1b` | `#c4cdce` | behind the panels |
| `--panel` | `#292929` | `#edf1f1` | panels |
| `--field` | `#363636` | `#dbe2e3` | keys and fields |
| `--part-of` | `#484848` | `#b3c0c3` | the chosen one, and a key under the pointer |
| `--seam` | `#393939` | `#c4cdce` | between panels |
| `--line` | `#494949` | `#a3b1b4` | hairlines |
| `--grid` | `#343434` | `#d8dfe0` | rules inside a chart |
| `--ink` | `#ededed` | `#10191c` | text |
| `--soft` | `#aeaeae` | `#475a60` | labels, frames, ticks |

The spectrum comes from `js/core/spectrum.js`: `cssLight(depth)` for CSS, `rgbLight(depth)` for a canvas, `lightAt(depth)` for
three.js. `depth` is 0 for the highest value (red) and 1 for the lowest (violet).

## Shared parts

Use these instead of drawing the same again.

### Charts: `plot(svg, spec)` in `js/core/plot.js`

Gives the closed frame, long and short ticks that point inwards on all four sides, axis names in italics, the reading under the pointer, and
**CSV** and **SVG** in the corner. A chart that has to be drawn by hand follows the same rules. Its frame is made of `rect` and `line`, because tests read the `path`s of a
chart as its data.

### Flat pictures: `js/core/paper.js`

- `drawAxes(pen, { left, top, right, bottom, width, height, at, place, font, serif, soft, names })` draws the frame, the ticks and the numbers
  outside it. Call it last: it clears what reaches beyond the frame.
- `readPlaces(canvas)`, called once, shows the coordinates under the pointer. `withoutAxes(canvas)` turns them off.
- `axed(canvas, across, up, names, options)` in `js/screens/shared.js` does all of this for a screen of the lab: it leaves room for the numbers, and its `axes()` is called last.
  With `scale` it puts the spectrum beside the frame. A screen with several small charts calls `drawAxes` with `alone: false`.
- Only for pictures with real coordinates. A maze, a network or an attention matrix has no axes.

### The bar of the player: `js/core/course.js`

```js
showCourse($("time"), [training, validation], { what: "the training loss above, and the validation loss below it" });
```

- `bar` is the `input[type=range]` of the player. Its `min` and `max` are set before the call.
- Every row is one strip, with one value for each place of the bar. All strips share one scale, which is logarithmic when the values span
  more than a factor of 50.
- Every row must be **low when it is good**: a likelihood or an accuracy is turned around first.
- `what` ends up in the `title` of the bar and says what the colour stands for. `places` is the full length while a run still grows.
  An empty list empties the bar.
- `--cut` is the place at which a run was changed in its middle. The bar has a gap there.
- `paintCourse` takes functions in place of values, for a page that has a scale of its own, as the cost surface has.

### The colour scale: `#depth-scale`

A framed strip with a tick at every number. It is shown wherever a picture uses the spectrum.

## Bringing a page to this look

1. Load `css/look.css` after `style.css` and the page's own file, and `js/theme-first.js` in the `head`.
2. Remove colours, typefaces, round corners and shadows of the page's own file that the shared files already give.
3. Draw charts with `plot`, axes with `drawAxes`, and give the player its spectrum with `showCourse`.
4. Turn loose numbers into a `dl`.
5. Look at it: dark and light, 1440 px and 390 px wide, by itself (`?alone`) and inside the lab (`playground.html?show=…`).
6. Add the page to `PAGES` in `backend/tests/browser/test_course.py` if it has a player, and run
   `pytest tests/browser/test_course.py tests/browser/test_figure.py` and the tests of the page.

## Where it stands

| Page | State |
| --- | --- |
| The cost surface, race, comparison of surfaces, maze, network, attention, GAN, diffusion, clusters, decision boundaries, physics, all labs | done |
| The lab (`playground.html`, `js/playground/`, `js/screens/`) | done. The test of models that only `?alone` shows (`js/playground/test.js`) still draws its rows by hand |
| Guide, list of simulations, introduction | done |
