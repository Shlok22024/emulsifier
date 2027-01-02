# Learning Roadmap

**Status, 2027-01-02:** stage 1, first bucket trained (90 of 270 songs). 89% right on hidden songs, pass mark 90%. Waiting for Shlok to check a sample of its answers.

## Goal

Two small models that work together, free and offline. The **judge** hears whether a transition is good and says what is wrong and where. The **mixer** decides how to join two songs, and tries again when the judge finds a fault. Today's hard-coded rules stay only as the score to beat.

Ordinary code still does the handiwork: reading files, finding beats, splitting stems, changing speed and pitch, and writing the mix. The models make the decisions.

## Stages

Each stage ends with a stop. Pass marks are proposals.

| Stage | What is built | Go on only if |
|---|---|---|
| 1. Judge: fit and faults | Learns what belongs together and recognises faults made on purpose | Right 9 out of 10 times on hidden songs |
| 2. Judge: taste | Learns from Shlok choosing the better of two short clips, about 50 times | Agrees on 8 of 10 new choices, and beats "reject every echo" |
| 3. Mixer: try and choose | Makes many different transitions for a pair, echo included. The judge picks | Shlok approves clearly more than 4 of 20 on new pairs |
| 4. Mixer: a model | Learns from the judge's scores where to leave, where to enter, how each stem moves, and how to ease tempo and tuning. Retries a few times, then gives its best attempt with a warning | Beats stage 3 on new pairs |
| 5. Phone | Speed test, then the app | |

Stage 3 is a stepping stone. The mixer is finished only when stage 4 is.

## Songs

- 300 songs in three equal groups of 100: old Bollywood, new Bollywood, and Western including rap and hip hop.
- Shlok makes a separate folder for them. The songs in it are only read, never changed. Their organised music folders are not touched.
- Prepared data is stored in `engine/.cache`: about 175 MB per song, so about 52 GB for 300 songs. Preparing takes about 40 seconds per song, 3 to 4 hours in all.
- Songs, prepared data and mixes are never committed (D-009).
- 30 songs, 10 of each group, are hidden from training from the start. No other version of a hidden song may be in training.
- Left out of training: Billie Jean, Ek Pal Ka Jeena, and any pair Shlok wants to test later. Also remixes, mashups, medleys and DJ mixes, because they already contain transitions.

## Batches

- A batch is 30 songs, 10 of each group. A bucket is 3 batches. The 270 training songs make 3 buckets.
- Training uses every song so far, not only the newest batch. Otherwise the model forgets the earlier ones.
- After each batch the computer measures itself on the hidden songs, each group separately. That shows whether more songs still help.
- Shlok rates only when a bucket is finished.

## Stage 1 in detail

1. **Prepare:** beats and stems for each song with the tools that exist. About 40 seconds per song.
2. **Fit:** the same moment of a song's stems belongs together. Stems that are shifted in time, moved in pitch, or taken from another song do not. The model learns to tell them apart.
3. **Faults:** good passages are damaged on purpose: a cut word, a tempo jump, a clash of keys, a gap, a loudness jump, two singers at once. The model learns which fault it is and when it happens.
4. **Both halves of every example come from the same recording**, so the model cannot learn that an old or noisy recording means good or bad.
5. **Test on hidden songs**, each group reported separately.
6. **Question without a hint:** where do Billie Jean and Ek Pal Ka Jeena fit best? Shlok hears a match at 0:39 of the second song. Neither song is used for training.

## Stage 1 results

Right = average of faults found and good passages passed, on 30 hidden songs. Guessing is 50%.

| Fault | 30 songs, v1 | 30 songs, v2 | 90 songs, v2 |
|---|---|---|---|
| Cut word | 81% | 76% | 81% |
| Tempo jump | 48% | 82% | 85% |
| Key clash | 66% | 58% | 74% |
| Gap | 88% | 98% | 99% |
| Loudness jump | 96% | 93% | 96% |
| Two singers | 93% | 91% | 92% |
| Two parts out of time | 67% | 89% | 92% |
| Notes of two parts clash | 83% | 91% | 91% |
| **Average** | **78%** | **85%** | **89%** |
| Good passages with a false alarm | 98% | 76% | 67% |

- v2 also practises on rendered audio of the training songs, and has a part that compares attacks at every delay. Both came from weaknesses seen in the first exam, so the hidden songs are no longer a fully untouched test.
- **Not usable as a judge of whole mixes yet.** On 24 graded mixes with singing and drums it reports faults at the transition of 12 of 14 approved and all 10 rejected ones, including all four Khair Mangda and Chunar blends. It also reports faults in untouched parts of the mixes. Only loudness jumps differ clearly: 1 of 14 approved, 7 of 10 rejected, but all rejected ones are echo outs, so this may only recognise that style.
- **Question without a hint:** with Billie Jean's drums, bass and music under Ek Pal Ka Jeena's music and singer, the bar at 0:39 ranks 2nd of 163, and 1st on notes alone. For seven other songs it ranks 22nd to 142nd. With only Billie Jean's singer over Ek Pal's band it ranks 57th. One question is not proof. The passage has almost no bass or singing, so there is little in it to clash.
- Key clash is the weakest and causes many of the false alarms. It gained most from more songs.
- The graphics card logged 1040 driver faults in two spells, both while it ran beside another heavy job, and became many times slower. None during training alone. Run one heavy job at a time. Songs prepared after the first spell were compared with fresh ones and are fine; those from the second spell were not compared.

## Known risks

- Natural music shows what fits, not what makes a good transition. Only Shlok's choices teach that.
- 39 graded mixes are too few, and 14 of the 17 rejected ones are echo outs.
- The mixer may learn to please the judge without sounding good. Shlok checks a sample in every round.
- All three groups are songs with singing. Film scores and solo piano are not covered, so the judge may be unreliable there.
- The PC has a 4 GB graphics card, so only small models can be trained.
- Claude cannot hear. Measurements are never reported as "it sounds good".
