# Decisions

Recorded once. Not reopened without new information.

- **D-001 · Everything runs on the device, for free.** No login, API keys, server or paid services. · Shlok's requirement · Final
- **D-002 · PC engine first, phone second.** The app is only worth building if the mixes sound good. · Agreed 2026-12-27 · Final
- **D-003 · Version 1 makes transitions, not full mashups.** Vocals over the other song's beat (acapella blend) is included as a transition type. · Shlok's direction 2026-12-27 · Final
- **D-004 · Peaks of both songs are protected.** This is the main complaint about existing auto-mix features. · Shlok's requirement · Final
- **D-005 · Beat This!, HTDemucs, Signalsmith Stretch.** Free, usable offline, MIT-licensed code. Rubber Band rejected because it is GPL or paid. Revisit if quality or phone speed is poor. · Provisional, awaiting listening and phone tests
- **D-006 · Native Kotlin app rather than Flutter.** The engine is native code and one platform is needed, so Flutter would add a layer without a benefit. · Provisional, awaiting phase 3
- **D-007 · "Peak" means the first time the main chorus or drop plays in full.** A leaves only after its peak, B is fully in before its peak. Leaving late in A and skipping little of B is rewarded, but a repeat of a chorus can be used in or lost to the transition. · Provisional, awaiting listening tests
- **D-008 · The louder song is turned down to match the quieter one.** Nothing is boosted or limited, so there is no added distortion. · Final
- **D-009 · Music, mixes and models are never committed to git.** Songs are copyrighted and the files are large. · Final
- **D-010 · Each recording's tuning is measured and corrected.** Real songs can sit up to half a semitone apart, which sounds sour when melodies overlap. Vocals are corrected; full blends are refused if the bands are more than 0.25 semitones apart. · Final
