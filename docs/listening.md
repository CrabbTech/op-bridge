# Listening: measurements, spectrograms and audio models

The model cannot hear. op-bridge gives it evidence about what the Field really played, and keeps the kinds apart:

1. **The human's ears** outrank everything else. What they say about a sound or a drum key is kept with it.
2. **Measurements** computed from the recorded audio, on every take and once for every sound. Numbers, not opinions.
3. **Spectrograms**, the same picture a person would look at, returned as an image.
4. **A listening model** (optional): a second model hears the recording and describes it. Its words are shown as one
   opinion and never replace a measurement.

- [Measurements on every take](#measurements-on-every-take)
- [The soundcheck](#the-soundcheck)
- [A mix, track by track](#a-mix-track-by-track)
- [Spectrograms](#spectrograms)
- [Google's models](#googles-models)
- [What their words are worth](#what-their-words-are-worth)
- [Optional local listener](#optional-local-listener)

## Measurements on every take

Every `play`, `record_to_tape`, `run_sequencer`, `play_arrangement_part` and vocoder take is captured
from the Field's USB audio while it plays, saved as a WAV with a JSON sidecar, and analysed in
[`src/op_bridge/player.py`](../src/op_bridge/player.py) (`analyze_take`):

- **which USB pair carried the live sound** (it follows the selected tape track; both channels
  count, so a sound panned hard to one side is found too). In 10-channel mode the main mix is
  measured separately and kept as a second file, `<take id>-mix`, which the other tools take as an id.
  While the tape plays along, earlier takes come back on their own tracks' pairs. The part is then looked
  for on the selected track, which the Field shows as a trace of noise on its channels, or on the one the human
  names; a part that stays silent there is reported as silent, with the tracks that did sound. Where no track
  is named, it is the pair where most of the part is heard and starts when it should;
- **peak, RMS and clipping fraction**;
- **spectral centroid** over the sounding parts of the take (median, min, max), a brightness measure;
- **notes heard**: for every note, at the moment it was really played (after swing and humanize),
  how far that pitch or its octave stands out above the spectrum around it, provided it has a peak of its
  own there and is not the slope of a louder neighbour; a note counts as heard at 8 dB or more. In 32 takes
  of the real Field that heard 96 % of the notes played and 16 % of the silent keys beside them. A note
  under a louder one a semitone away cannot be told from the other's wobble (1.5 % of the notes in those
  takes): its `heard` is `null`, and `notes_covered` counts it instead of `notes_checked`. A note the
  score bends is marked `bent` and counts when anything sounds between its pitch and two octaves in the
  bend's direction, because how far a full bend goes is part of the preset. Each note also gets its onset
  offset in milliseconds, placed to about one, `null` when nothing new started there. The counts cover the whole score; the
  result lists the first 64 notes and, in a longer score, the ones that were not heard. This is a check,
  not proof: a pitch that still rings from an earlier note counts as heard, and a noisy or heavily
  modulated sound can hide a note that did play.

Drum takes are judged differently, because percussion has no pitch to check: a hit counts as heard
when something new starts to sound near its beat, closer to it than to the neighbouring hits. The
result reports `hits_heard` and the timing in milliseconds. That proves the timing, not which drum
played: a wrong kit in the slot passes.

When one of the Field's sequencers is on, the notes that sound are not the ones the bridge sent. The Field sends
them back over MIDI, so the take is judged by those, keeps them, and says so under `played_by_the_field`;
`score_from_take` makes a score of them. A key somebody touches during a take comes back in the same way. It is
mentioned there, and the score's own notes are judged as always. `audition` and `soundcheck` say when a running sequencer
has spoiled them.

On demand, `measure_take(id)` goes further: six band levels (sub, bass, low_mid, mid, presence,
air), a pitch track with vibrato rate and depth, the first twelve harmonic levels, periodic
movement (an LFO, phaser or tremolo shows here), and onsets. `speech_intelligibility(id)` scores a
vocoder or vocal take with STOI against the speech that was sent. The analysis code is
[`src/op_bridge/analysis.py`](../src/op_bridge/analysis.py).

## The soundcheck

Every song starts with `soundcheck()`. You load other sounds between two songs and turn knobs, so the bridge first reads off the
Field what all sixteen slots hold now. That takes ten seconds and tells for certain which sound it is, but not what it sounds like: the
names say little, and the files hold numbers. So every sound that nobody has listened to plays the same test, once:

- **A synth sound, 20 s**: a short note, a long one, five notes from low to high, one soft and one hard, a chord, and one key
  over another. Measured are how fast it speaks and how long it rings, whether it holds or fades, whether it plays chords or one
  note at a time (and whether it slides), the pitch and the brightness of every octave, what striking harder does, and whether
  its level, brightness or pitch move by themselves.
- **A drum kit, 26 s**: its 24 keys, one a second, each cut out and classified.

Then, with a Google key saved, Gemini listens to the recording and says what cannot be measured: what the sound resembles, its
character, what it is good for, which drum each key is ([below](#googles-models)). `hear=false` leaves it out.

The result goes onto the sound's card (`library/cards.json`, the recordings are in `library/checks/`). The card belongs to the
sound and not to the slot: move the sound, and everything known about it moves along. `sounds` shows the sixteen slots and the
library, `sounds("synth 3")` one sound with sentences on how to write for it, and every score is checked against the sound it
is for (`fit`), the parts of an arrangement against each other (`together`).

A sound whose knobs you have turned is tested as it is now, and what was found is kept while the slot holds it. When it still sounds
the same, what Gemini said of the original counts for it, too: two soundchecks of one sound were at most 0.2 apart on the owner's
Field, and the two most alike of eight sounds 1.03. The code is [`soundcheck.py`](../src/op_bridge/soundcheck.py) and
[`library.py`](../src/op_bridge/library.py).

## A mix, track by track

With the Field's USB audio in 10-channel mode, a take recorded over other tracks also says under `mix` how the tracks stand to
each other: how loud each is and in which band, where two are about equally strong in the same band, which one is buried under
another, and whether the main mix is at full scale. `measure_take` gives the whole table for the `-all` file of a tape backup.

## Spectrograms

Takes from `play`, `play_drums`, `run_sequencer`, the vocoder and USB-input tools, auditions and seeds
are saved with a spectrogram PNG (1200 × 400, time left to right, 0 to 8 kHz bottom to top, red
lines at score marks). `view_spectrogram(id)` returns it to the model as an image;
`view_spectrogram(id, log_frequency=true)` draws one from the WAV of any take on a logarithmic axis
from 30 Hz with gridlines, which shows bass detail the linear view hides.

<p align="center">
  <img src="assets/spectrogram-voices.png" width="100%" alt="Spectrogram of a four-bar rehearsal of the voices part: stacked horizontal harmonic lines that change with each chord, with two upward bends.">
</p>

<sub>Rehearsal of the "voices" part at 80 BPM, recorded from the Field's USB audio on 2026-09-30.
The pitch-bend rises written into the score show near 2 s and 8 s. The take's analysis heard 16 of
16 notes.</sub>

## Google's models

Save `GEMINI_API_KEY` in `~/Music/op-bridge/secrets.env` (under `OP_BRIDGE_HOME` if set), for example with
`bash scripts/set-secret.sh GEMINI_API_KEY` ([setup.md](setup.md#secrets)). The file is read anew for each request, and the key
is kept nowhere else. `get_status` says under `listeners` whether there is one, without asking Google.

```python
soundcheck()                                                    # what every sound is like, what the drum keys are
listen_to_take(id, backend="gemini", intent="the new bass carries the chords and leaves the kick free")
listen_to_take(id, backend="gemini", question="What happens in the last four seconds?")
```

- **A sound**: once a key is saved, every sound that no model has described yet goes to Gemini with its soundcheck; `hear=true` asks
  again, `hear=false` sends nothing. The model gets the recording and nothing else, because it repeats what it is told. It answers in
  a fixed form: what kind of sound it is, what it resembles, its character, what it would be good for, how to write for it. The
  words go onto the card, apart from the measurements.
- **A kit**: it names each of the 24 keys and describes it in a few words.
- **Random sounds**: `sound_search` sends its rolls one after the other in one recording, with what you asked for, and gets for each
  a few words and how near it comes. Asked in this way to find the owner's eight sounds by the owner's own words, Gemini had the
  right one among its first two seven times, and first three times. So two rolls are kept, and you compare them.
- **A mix**: it gets the main mix, what the mix is meant to do and what plays on each track, and names at most three problems, each
  with its time and one change. The measured levels stand beside its answer; it is not told them, because it would repeat them.
- **Any question** about 1 to 30 seconds of a recording.

Only these calls send audio to Google, and only the stretch asked about, as 16 kHz mono. A soundcheck sends its test notes and
nothing else; for a mix your intent and the names of the parts on its tracks go along. A sound or a kit usually costs one to two
cents, ten at most. Each review is kept under the session's `reviews/` with the answer, the token usage and an estimate from
Google's published prices, which is not a bill. An answer that was blocked or cut off is marked `usable: false`. `cancel_job`
stops a request, but Google may still bill it.

## What their words are worth

A model that talks well about sound has not necessarily heard it, so the bridge shows a model's words in its table only
after the model has passed a test on the owner's own sounds. `scripts/eval_hearing.py` runs it, one part at a time, and never
spends more than its `--budget`. The owner's ears decide:

| Part | Passed when | gemini-4-carbon, 2026-12-22 |
|---|---|---|
| `--part sound` | you say that three quarters of its descriptions fit | 7 of 8 |
| `--part kit` | it names three quarters of the keys you have labelled, and more than the bridge's own classifier | 50 of 59 in three kits, the classifier 31 |
| `--part mix` | it names three of four faults put into your mixes, and finds fault with one untouched mix at most | not passed: 2 of 4, and all 3 |

Six of Google's models were tried on the same recordings that day. What came out:

- **Drum keys**: the owner first went through the names gemini-4-carbon gave the keys of two kits with common drum sounds, and
  corrected 5 of 48; a near miss counted as right. Against those labels, and eleven on a third kit of odd electronic sounds, it
  had 50 of 59 right in a new run, with crash, ride and tambourine added to the names it can choose from. By the first
  48 labels gemini-3.1-pro-preview had 34 right, gemini-4-neon 32, and the bridge's own classifier 22: it takes a shaker for a
  hat and calls most cymbals and bells "perc". So the names of a model that has passed replace the classifier's, and the
  owner's replace both.
- **Mixes**: nobody passed. gemini-4-carbon and gemini-3.1-pro-preview named 2 of 4 faults and complained about every
  untouched mix, gemini-3.8-flash 2 and one, gemini-4-neon none of either. Three of the four did not notice a main mix
  clipped by 12 dB. The measured levels do.
- **It says nearly the same twice**: the family was the same for 6 of 8 sounds, 54 of 64 choices were, and most words.
- **It does not admit what it cannot hear.** With the chord cut out of the recording it was unsure for 2 of 8 sounds and
  reported a chord for the others. So what a sound can do is only taken from the measurements.
- With the chord there, it told chords from single notes for all eight sounds, both times.

A sound is shown with its opinion only when the model also got at least half of the questions right that the measurements answer
too. That sorts out a model that heard next to nothing; how well it hears is for your ears to say. Its names for the keys of a kit count only when they lie on keys as dark or as bright as such drums usually are,
better than when all are moved by a key: else it may have lost count. In all 15 answers of four models that day they did.

## Optional local listener

`listen_to_take` asks Qwen2-Audio on this Mac when no backend is named. With `uv` and the Hugging Face `hf` CLI installed, on
Apple Silicon, run this from the checkout:

```sh
python3 adapters/qwen_audio/setup.py
```

This installs the pinned 4-bit `mlx-community/Qwen2-Audio-7B-Instruct-4bit` checkpoint and an isolated
Python 3.11/MLX runtime under `~/Music/op-bridge/listener` (or `OP_BRIDGE_LISTENER_HOME`). The model
files occupy about 6.6 GB. The bridge's Python dependencies do not change. Setup records model
revision, package versions and file hashes in `runtime.json`; it can be rerun at the same pins.

Inference runs offline, never downloads a model, runs one model process at a time and releases the memory after each
request. `id` may be a take, seed or audition id or an absolute WAV path; a job is returned at once, `job_status` has the
result and `cancel_job` stops it.

The adapter includes a scoped correction for its pinned MLX-Audio revision: reference Whisper/Slaney
features and valid audio lengths replace the port's HTK features and fixed padded-token count.
[`adapters/qwen_audio/test_frontend.py`](../adapters/qwen_audio/test_frontend.py) checks the features
and attention equivalence in the isolated runtime. On the real Field it told broad timbres apart with a neutral question, and
invented instruments in layered audio; long questions and lists of possible sounds made that worse. It answers in plain words
only, so it takes neither `hear` nor `intent`.

## What the listeners are not

Every model hears one channel up to 8 kHz: nothing about stereo or air. Exact notes, chords and tempo are for the measurements.
Measurements are not listening either, and a fluent description is not a good track: compare a take
before and after one change, and let a human listen.
