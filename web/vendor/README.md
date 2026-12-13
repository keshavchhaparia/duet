# web/vendor

Code the pages load, built into single files that are committed, so the server needs no Node and the
pages no build step.

## duet-ui.js

The chat components (buttons, date, form, card, link) as React, drawn in a shadow root per component.
`web/flows-components.js` imports it. The source is `ui/` at the top of the repo; see `ui/README.md`
for what is in it and how to rebuild it.
