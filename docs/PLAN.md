# Emulsifier Plan

**Started:** 2026-12-27 · **Target:** 2026-12-29 (can stretch if the engine needs more work)
**Phone:** Samsung S25 Ultra, 512 GB

## Goal

Pick two songs, get one new audio file in which song A moves into song B the way a DJ would do it. Everything runs on the device. No login, no API key, no cost.

## What a good mix means here

1. The beats line up during the transition, downbeat on downbeat.
2. The peaks of both songs (main chorus or drop) play in full. Neither song is chopped in half just to make the join easy.
3. Two lead vocals never fight each other.
4. Any pair produces a mix. A difficult pair gets a simpler transition, not a bad blend or an error.

## Transition types

The engine scores each type for the pair and uses the best. "Try another version" uses the next best.

| Type | What you hear | Used when |
|---|---|---|
| **Acapella blend** | A's vocals carry on over B's drums and bass, then B takes over | Tempo and key can be matched, A has a clear vocal phrase, B has a stretch without lead vocals |
| **Beatmatched blend** | A's and B's beats run together, bass swaps from A to B on a downbeat | Tempo can be matched, but there is no good vocal phrase |
| **Drum bridge** | A thins out to drums, B comes in over them | Tempos match, keys clash |
| **Echo out** | A's last phrase echoes away, B starts on its downbeat | Tempos are too far apart |

The acapella blend lasts for the transition only. A full-song mashup is not part of version 1.

## Starting rules

These numbers are ASSUMPTIONS to be tuned by listening.

- **Tempo:** compare B's tempo with A's at half, normal and double speed, and use the closest. Up to 8% stretch counts as good. Between 8% and 15%, only isolated vocals may be stretched. Above 15%, use echo out.
- **Where the stretch goes:** both songs play at their own speed outside the transition. In an acapella blend only A's vocals are stretched. In the other blends the tempo glides from A's to B's.
- **Key:** in an acapella blend, A's vocals may shift by at most 2 semitones. Other blends are not shifted, because A would audibly jump in pitch. If keys clash, use a drum bridge.
- **Length:** 4, 8 or 16 bars, starting and ending on a downbeat.
- **Peaks:** the highest-energy sections of A and B are protected. A may not leave before its peak ends. B may not enter after its peak begins.
- **Output:** 44.1 kHz stereo, 24-bit FLAC, loudness matched between songs, no clipping.

## Engine steps

1. Read both files.
2. Find beats and downbeats (Beat This!).
3. Split into vocals, drums, bass and other (HTDemucs).
4. Find key, energy, vocal phrases and protected peaks (own code).
5. Score every allowed exit point, entry point and transition type (own code).
6. Stretch and pitch shift the transition audio (Signalsmith Stretch).
7. Render the FLAC, plus a small text report saying what was chosen and why.

## Phases

### 1. Engine on PC
- [x] One command takes two songs and writes one FLAC and a report.
- [x] Automated tests pass: beat alignment, protected peaks, no clipping, fallback for impossible pairs.
- [ ] About 10 real pairs rendered, including deliberately bad ones.
- [ ] Shlok listens on IEMs. **Gate: phase 2 starts only when he is happy with the mixes.**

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
