# Decisions

Recorded once. Not reopened without new information.

- **D-001 · Everything runs on the device, for free.** No login, API keys, server or paid services. · Shlok's requirement · Final
- **D-002 · PC engine first, phone second.** The app is only worth building if the mixes sound good. · Agreed 2026-12-27 · Final
- **D-003 · Version 1 makes transitions, not full mashups.** Vocals over the other song's beat (acapella blend) is included as a transition type. · Shlok's direction 2026-12-27 · Final · **Replaced in part by D-011**
- **D-004 · Peaks of both songs are protected.** This is the main complaint about existing auto-mix features. · Shlok's requirement · Final
- **D-005 · Beat This!, HTDemucs, Signalsmith Stretch.** Free, usable offline, MIT-licensed code. Rubber Band rejected because it is GPL or paid. Revisit if quality or phone speed is poor. · Provisional, awaiting listening and phone tests
- **D-006 · Native Kotlin app rather than Flutter.** The engine is native code and one platform is needed, so Flutter would add a layer without a benefit. · Provisional, awaiting phase 3
- **D-007 · "Peak" means the first time the main chorus or drop plays in full.** A leaves only after its peak, B is fully in before its peak. Leaving late in A and skipping little of B is rewarded, but a repeat of a chorus can be used in or lost to the transition. · Provisional, awaiting listening tests · **Replaced in part by D-012**
- **D-008 · The louder song is turned down to match the quieter one.** Nothing is boosted or limited, so there is no added distortion. · Final · **Replaced in part by D-013**
- **D-009 · Music, mixes and models are never committed to git.** Songs are copyrighted and the files are large. · Final
- **D-010 · Each recording's tuning is measured and corrected.** Real songs can sit up to half a semitone apart, which sounds sour when melodies overlap. Vocals are corrected; full blends are refused if the bands are more than 0.25 semitones apart. · Final · **Replaced in part by D-011**
- **D-011 · Styles are drum bridge, gradual handover and echo out.** Vocals alone over the other beat was rejected in round 1. Tuning is now used to stop notes clashing, not to shift vocals. · Shlok's listening feedback 2026-12-28 · Awaiting round 2
- **D-012 · Mixes are about 3 minutes, 3:30 at most.** Each song plays one full peak, not the whole song, and A may start partway in. · Shlok's requirement 2026-12-28 · Final
- **D-013 · B may be lifted by up to 6 dB as it lands.** Older masters sound weak after modern ones. Still no limiter: the whole mix is turned down if it would clip. · Awaiting round 2
- **D-014 · Mix files are named "Song A x Song B - V1".** New renders take the next free number and never overwrite. · Shlok's requirement · Final
- **D-015 · A's singer stops at the end of a line, never on a timed fade.** · Shlok's round 2 feedback, approved in round 3 · Final
- **D-016 · Choosing whether song A needs its intro is left until the engine is finished.** Until then A may start partway in. · Proposed 2026-12-28 · Provisional
- **D-017 · Output has one folder per combination.** Current mixes, `Notes.txt` with scores and feedback, `Older/` for replaced versions, and one `Overview.txt`. The engine adds to the notes and never rewrites them. · Shlok's choice 2026-12-28 · Final
- **D-018 · The app never shows album images.** A particle orb takes their place. Covers may be read for colour only. · Shlok's requirement 2026-12-28 · Final
- **D-019 · Of two versions, one starts song A from its beginning and the other partway in.** Shlok then labels whether A needs its beginning. · Agreed 2026-12-28, built 2027-01-01 · Final
- **D-020 · For large tempo changes, drum hits are moved, not stretched.** Stretching by 25% smeared them: 37% landed within 10 ms, against 80% when moved (same measurement). · 2027-01-01 · Provisional, awaiting Shlok's verdict on the tempo slide
- **D-021 · In a tempo slide only the sound above 1200 Hz is moved hit by hit. Below that, whole notes are stretched and joined only where a new note starts.** Long 808 notes live in the drum track, and cutting them at every hi-hat caused the jitter and static Shlok heard. · 2027-01-01 · Replaces D-020 in part, awaiting his verdict
- **D-022 · Melodic blend for songs led by voice and melody.** Never two singers or two clashing bass lines at once. Times were chosen by hand for the first four mixes; the engine must learn to choose them. · Style approved by Shlok 2027-01-01 · Final
- **D-023 · Every mixing decision is made by rules in the engine, on the device.** No AI service, online or by API. When Claude finds a better way by hand, it becomes an engine rule with a test against the approved mixes. · Shlok's requirement 2027-01-01 · Final
- **D-024 · Music without steady drums or singing gets its own rules.** Bars mean nothing there, so the engine listens for phrases, resting chords, shared notes, swells and silences. No echo on such music. If no good meeting point exists, it says so instead of making a bad mix. · Shlok's verdicts on In The Pool and Mia & Sebastian's Theme, 2027-01-01 · Final
- **D-025 · "No suitable transition" is a last resort, never a default.** The engine must first search the whole of both songs with every style, then search again with looser limits, and also try the other order. Only if nothing passes may it say so, and then it gives the reason and still offers its best attempt. Two good songs must not be refused because the first few ideas failed. · The fail-safe is Shlok's requirement 2027-01-01; the exact steps are Claude's proposal · Not built yet, replaces the last sentence of D-024
