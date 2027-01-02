# Emulsifier Plan

**Started:** 2026-12-27 · **Target:** 2026-12-29 (can stretch if the engine needs more work)
**Phone:** Samsung S25 Ultra, 512 GB

## Goal

Pick two songs, get one new audio file in which song A moves into song B the way a DJ would do it. Everything runs on the device. No login, no API key, no cost.

## What a good mix means here

1. The whole mix is about 3 minutes, 3:30 at most, with a good part of both songs.
2. A plays one full peak (chorus or drop) before it leaves. B plays one full peak after it arrives.
3. A never cuts out all at once, and the energy never dips on the way across.
4. B arrives on a part people recognise: its beat drop or main riff, not a lone opening note.
5. The beats line up, downbeat on downbeat.
6. Any pair produces a mix. A difficult pair gets an echo out, not a bad blend or an error.

## Transition types

Each version uses a different one where possible, best first.

| Type | What you hear | Verdict |
|---|---|---|
| **Drum bridge** | A thins to its drums, which carry on until B's beat or riff lands, then fade under it | Approved in both directions, round 2 |
| **Gradual handover** | A's vocals carry on over its own drums and bass while the tempo moves to B's, and stop at the end of a line. B's riff lands on A's drums, then B's drums take over | Approved in both directions, round 3 |
| **Echo out** | A's last beat echoes away, B starts on its beat | Effect approved. B keeps the notes that lead into its riff, without drums. Approved |
| **Tempo slide** | A's singer finishes a line, then its beat slows down or speeds up into B's tempo, and B starts whole on its first beat. Only with `--slide` | On trial. First try: landing good, bass distorted. Bass rebuilt, waiting for Shlok |
| **Melodic blend** | For songs led by voice and melody. A's singer finishes, B's music rises through the pause, basses swap, and B's singer enters only after A's has stopped. The engine finds the place itself (`blend.py`) | Approved in both directions, 2027-01-01, with places picked by hand. The engine's own picks await his verdict |

Vocals alone over the other song's beat (round 1) was dropped: it sounded abrupt or dull.

## Rules

Tuned by listening. The values are at the top of `planner.py` and `analysis.py`.

- **Length:** 50-105 s of each song, about 80 s ideally. A starts from its beginning if a good exit comes early enough, otherwise partway in, on a clean bar.
- **Tempo:** half, normal or double time, up to 8% apart. Further apart uses echo out. The tempo glides before B lands, then B plays at its own speed.
- **Landing:** the bar where B's drums, bass and melody arrive together. B's intro is heard before that only if it is busy enough (5 notes per bar).
- **Notes:** if keys or tuning clash, the two songs' bass lines swap instead of overlapping.
- **Volume:** the louder excerpt is turned down. B is then lifted by up to 6 dB as it lands if it would sound weaker than A, easing off over 24 bars.
- **Vocals:** A's singer never stops mid-line. A pause of a bar or more at the landing is used as the stop. Otherwise the line finishes over B's beat, unless B's singer comes in.
- **Beat grid:** the whole song is counted at one tempo, a missed first beat is added back, and bar lines follow the song's sections when the beat finder is divided. If a song was made to a fixed click and the count slips, the click is used instead.
- **Peaks:** loud, sung, repeated sections, plus the 8 bars after a clear bass drop. Hearing a second peak is worth extra.
- **Two versions:** one starts A from its beginning, the other well into the song (past the first eighth, wherever sounds good, not necessarily the middle).
- **Film music and solo piano** (no steady drums, no singer): worked out in seconds and notes, not bars. Never an echo, never a silence. Best is a last chord that rings about a second longer, then a theme that shares its notes (70% or more). A small leftover figure is heard once and lands on its home note. Next best: B rises under A's long last chord. Last: B's entrance replaces A's final hit. A is gone within seconds, and B enters as loud as A ends. Without a good meeting point the engine says so.
- **Melodic blend:** starts where A's singer rests for a bar or more, and arrives where B's band lands or its singer enters. At least a bar of music between the singers, a beat from either song under the landing, and never more than 4.5 dB thinner than the songs. Song A starts with a little music before a line. Song B never stops just before its big moment.
- **Song starts:** `--can-cut` says that A does not need its beginning.
- **Echo:** if A's singer has just begun a new line, that line is left out. A must leave on a loud beat, so there is something to echo. If B's riff starts just before the bar, those notes come in without drums.
- **Output:** 44.1 kHz stereo, 24-bit FLAC, no clipping.

## Engine steps

1. Read both files.
2. Find beats and downbeats (Beat This!).
3. Split into vocals, drums, bass and other (HTDemucs).
4. Find key, tuning, energy, vocals, peaks and landing points (own code).
5. Score every allowed exit point, entry point and transition type (own code).
6. Stretch the transition audio (Signalsmith Stretch).
7. Render the FLAC, plus a small text report saying what was chosen and why.

## Phases

### 1. Engine on PC
- [x] One command takes two songs and writes one FLAC and a report.
- [x] Automated tests pass: beat alignment, full peaks, no dips, no clipping, fallback for impossible pairs.
- [ ] About 10 real pairs rendered, including deliberately bad ones.
- [ ] Shlok listens on IEMs. **Gate: phase 2 starts only when he is happy with the mixes.**

### Next: more song pairs
- [x] Niggas In Paris x The Real Slim Shady: two echo outs approved 2027-01-01 (140 and 104.5 BPM are too far apart to blend). A tempo slide is on trial.
- [x] Khair Mangda and Chunar, both directions, two melodic blends each. All four approved 2027-01-01, with blend points picked by hand.
- [x] The engine finds melodic blend points itself and offers the style without being asked.
- [x] Shlok's next combination, with no times or styles chosen by Claude: In The Pool and Mia & Sebastian's Theme, 2027-01-01. **Failed, all four rejected.** Without singers or drums the engine fell back to echo out, and it compared neither notes nor phrase endings.
- [x] Music without singers or drums: four hand-made blends approved 2027-01-01, then turned into engine rules (`score.py`, `cinematic.py`). Given only the two songs, the engine finds all four approved handovers itself.
- [x] Blind test on two unseen soundtracks: Hedwig's Theme and the Imperial March, 2027-01-01. **Failed.** One direction refused, the other rejected: the handover sat in the near-silent middle of the March, and matching loudness pulled a full orchestra down to it. The engine can only leave on a resting chord, which busy orchestral music rarely has.
- [x] Four hand-made orchestral blends (`experiments/orchestral_blends.py`) judged 2027-01-01. Rejected: cutting a loud tense chord into a loud opening. 6/10: quiet to quiet. Good: quiet rest answered by a soft theme before its swell, and a final hit ringing into a rising build-up; both repaired and approved on the second try. A new Hedwig x March handover (V3: the great last C chord rings into the March's build-up) was approved too. Learned: remove leftover tails of notes from before a cut, and hold the last chord at the incoming loudness until the new song is there. Only what Shlok approves becomes engine rules.
- [x] Engine taught on 2027-01-01. Given only the two songs, it finds all three approved orchestral handovers, and the approved In The Pool and Mia mixes come out identical to before. All 90 ordered pairs of the 10 songs get a transition. Only the approved pairs have been judged by ear.
- [x] Test on six unseen songs with singing and drums, 2027-01-01. **Failed: 2 of 12 approved.** Both are gradual handovers between two Michael Jackson songs 4% apart in tempo. All 10 echo outs were rejected.
  - Songs more than 8% apart in tempo (`MAX_STRETCH`) can only get an echo out. This forced 8 of the 12.
  - Version 2 must be another style than version 1, even if it is worse. This caused the other 2 echo outs.
  - Echo out counts as a success, has no penalty for a tempo jump, and no mix needs a minimum quality. So the fail-safe never sees a bad pair.
  - Echo out never checks whether song B is in the middle of a word (`_mid_line` is only used on A). Billie Jean entered inside "queen".
  - Echo out repeats A's last beat, whatever is sung on it, and B starts at its own tempo at once.
  - Tuning differences are measured but never corrected, they only rule styles out. Shared riffs are not looked for.
  - Rules were tuned on the same songs they were tested on. Lessons from film music are only used for film music.
- [x] Direction agreed on 2027-01-02: a judge model and a mixer model that learn, see [LEARNING.md](LEARNING.md).
- [ ] Shlok approves stage 1. Idea kept for the mixer: start song B at A's tempo and ease it back to its own.
- [ ] Shlok adds songs and names combinations as `Song A -> Song B`.
- [ ] Two mixes per combination, in different styles, best first. Where possible one starts song A from its beginning and the other partway in.
- [ ] Batches of 4-5 combinations. Fix what he finds before the next batch.

### Output folders
```
output/
  Overview.txt                      every combination: style, length, score, status
  Beat It x Y Que Fue/              one folder per combination, first song first
    Beat It x Y Que Fue - V1.flac   only the current mixes
    Beat It x Y Que Fue - V2.flac
    Notes.txt                       how each was made, score, feedback, needs its beginning or not
    Older/                          replaced mixes, e.g. "... - V1 (first try).flac"
```

### Ideas for the app
- Look and feel: see [UI.md](UI.md).
- Listen first, save after. An unsaved mix is temporary. Saved mixes go to the phone's Music folder.
- Save as "Best quality" or "Smaller file". Measured on three real mixes of about 3 minutes:
  24-bit FLAC 31-34 MB, 16-bit FLAC 16-18 MB, highest-rate MP3 about 7 MB.
  24-bit at maximum effort saves only about 2%. 16-bit is CD quality, the same as Shlok's Beat It file; the difference is at -96 dB, below hearing.
- Shlok's rule: no compression that costs sound quality, unless the user picks it.

### Before release: where should song A start?
Deferred until the engine is finished, proposed 2026-12-28. Some songs need their opening (Beat It), others work from any strong section (Y Que Fue).
- Automatic guess from: how much of the song sits at full energy (Y Que Fue about 70%, Beat It about 40%), how much it builds, and how distinct the intro is.
- A "start from the beginning" switch in the app, because fame and nostalgia cannot be measured from audio.
- Needs 15-20 songs labelled by Shlok as "needs its intro" or "can start anywhere".

### 2. Phone speed test
- [ ] Beat and vocal-splitting models run on the S25 Ultra, with time and memory measured.
- [ ] If splitting is too slow, split only the part around the transition.

### 3. Android app
- [ ] Pick two files, tap Mix, play, save, try another version.
- [ ] Works in airplane mode.
- [ ] Output matches the PC engine by ear on the same pairs.

### Later
Modern UI, more than two songs, saved mix recipes, optional login.

## Risks

- Vocal splitting speed on the phone is UNKNOWN. No published figure was found.
- Peak detection is a guess based on energy and repetition. It will sometimes pick the wrong section.
- Songs recorded without a click track drift in tempo, so stretching must follow the beats, not one average tempo.
- The Android NDK, needed for native audio code, is not installed in the default SDK folder.
