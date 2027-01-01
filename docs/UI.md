# App look and feel

Shlok's ideas, first collected 2026-12-28. To be refined. Built in phase 3, after the engine and the phone speed test.

## Wanted
- **Modern look.** Must not look like a skeleton Android app.
- **No album images anywhere.** The app cannot know where a user's files came from.
- **Particle orb** where a music player normally shows the cover, with the progress bar and controls below it.
  - A sphere made of tiny dots, faint at rest and clearer when the surface moves.
  - Turns slowly, smoothly and constantly, like a disco ball.
  - Waves run over its surface in response to the audio, like the waveforms in DJ software.
- **Orb colours from the two covers.** Song A's and song B's colours flow into each other as a gradient. The covers are only read for colour, never shown.
  - Order: cover inside the audio file, then an internet lookup, then a fallback colour (to be chosen).
- **Progress bar with the transition marked.** Light for unplayed, slightly darker for played, yellow from the start to the end of the transition, so a user can jump straight to it.

## Found when checking
- Both current songs have a cover inside the file, so neither needs the internet.
- The most common colour does not work: Beat It gives near-black, grey and beige, Y Que Fue gives black and grey.
- The strongest real colour does not fully work either: both give nearly the same brown (#986949 and #a96e49). Y Que Fue also has small areas of teal (#38b0ae) and purple (#c04cc1).

## Preview
`preview/build.py` writes `output/Orb preview.html`: the orb, progress bar and colours with two real mixes. Opens offline with a double-click. It contains music, so it is never committed or uploaded. It tries out the proposals below, which still need Shlok's verdict.

## Proposed, not agreed
- Ignore black, white and grey. If both songs give a similar colour, use the next colour from one of them. Brighten if too dull for a dark screen.
- Song A's colour leads at first, both flow during the transition, song B's leads after it.
- Fallback colour is picked from the song itself, so the same song always gets the same colour.
- Internet lookup is optional and asks first. It sends the song's name to an outside service, and the app must still work fully offline (D-001). Service not chosen.
- Tapping the yellow section starts playback a few seconds before the transition.

## Open
- Fallback colours, exact yellow, orb detail, all other screens.
- Whether the orb runs smoothly without heavy battery use on the S25 Ultra: UNKNOWN until tested.
