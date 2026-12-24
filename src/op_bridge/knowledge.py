"""What the model needs to know to wield the OP-1 field. Served through the MCP server so it travels with the bridge."""
from __future__ import annotations

import os
import re
import unicodedata
from importlib import resources

from . import session
from .notes import DRUM_FIRST_NOTE, DRUM_LAST_NOTE, FIELD_KEYS
from .presets import DBOX_PARAMS, DRUM_ENVELOPE, ENVELOPE, ENVELOPE_SHIFT, FX_TYPES, LFO_SHIFT, LFO_TYPES, PLAY_MODES, SYNTH_ENGINES
from .score import SCORE_GUIDE
from .sequencers import SEQUENCER_GUIDE

REFERENCE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "docs", "reference")
# A wheel ships docs/device.md inside the package (pyproject's force-include) because a wheel install has no checkout to read
# it from; a checkout has no copy there and reads its own docs/device.md.
PACKAGE_DOCS = resources.files(__package__).joinpath("docs")
DEVICE_BRIEF_MISSING = "device brief not found: neither the installed package nor a checkout has docs/device.md"
# Teenage Engineering's documents are not distributed with the bridge; docs/reference/README.md says how to add them
_WHERE = "(docs/reference/README.md in a checkout says how; an installed copy reads the same files from the folder reference in OP_BRIDGE_HOME)"
MANUAL_MISSING = ("manual not found: Teenage Engineering's user guide is not distributed with op-bridge. Download the PDF from "
                  f"https://teenage.engineering/guides/op-1 and run: uv run scripts/extract-manual.py <pdf> {_WHERE}. "
                  "get_guide('device') holds what was verified on the real device.")
MIDI_MISSING = (f"MIDI reference not found: Teenage Engineering's MIDI tables are not distributed with op-bridge {_WHERE}. "
                "get_guide('device', section=3) lists what the Field obeys, section 9 what was verified.")

OVERVIEW = """OP-1 field in one page.

The Field is a portable synthesizer, sampler, drum machine, four-track tape recorder and mixer.
Four modes: synth, drum, tape, mixer. A sound (synth preset or drum kit) is four modules on the
track keys T1 to T4: engine, envelope, FX, LFO. Eight synth slots and eight drum slots sit on keys
1 to 8. Encoders are blue, ochre, gray, orange; every page has four of them.

How a track gets made on the Field: pick or design a sound, play it, record it to one of the four
stereo tape tracks, overdub the other tracks, then balance levels, pan, EQ, master FX and drive in
the mixer. The tape is six minutes long; up to eight tapes with four tape styles.

What this bridge lets you do over USB MIDI (TE's firmware 1.7 MIDI map; items marked * were verified
on Tyler's Field, see get_guide("device"); the rest is TE's documentation, not yet tried here):
- play notes with velocity *, only on the Field's configured MIDI channel *; pitch bend; hold notes
  with the sustain pedal CC 64
- load any synth or drum slot (program change *), switch synth/drum mode (CC 93 *)
- shape the loaded sound live: the four engine encoders (CC 46-49; 46 *), envelope ADSR (50-53),
  FX encoders (54-57), LFO encoders (58-61), randomize (62) the patch. A program change does not reload a
  patch *: live edits stay until revert_sound (63) brings the saved preset back, from firmware 1.7.6 on *.
  So try things out, and revert before you rely on a sound as it was saved
- master bus: master FX encoders (70-73), master out (74-77, TE's "master compressor parameters";
  left/right/drive/release is the bridge's reading of that page), EQ (90-92). Drive narrows the difference between
  loud and quiet and distorts when high, release sets how quickly, and long ones pump (TE's guide); set_master has
  how to listen to it
- mixer: per-track volume, pan, mute (CC 7/10/9 on MIDI channels 1-4 = tracks 1-4; mute *, and the
  USB pairs are post-mixer *)
- tape transport: play, stop, jump to start (CC 105/104/84 *), next bar *, previous bar * (the first goes
  to the start of the bar it is in), jump to end, loop in/out/toggle
- tempo: CC 80 (40-180 BPM in TE's steps *), sent with a score's tempo before it plays. What the MIDI clock
  does depends on the sync mode the human has chosen (human_steps sync_mode). On beat match, the one for
  this bridge, the Field keeps the time: the tape runs at its own speed whatever clock comes in *, and MIDI
  start, continue and song position do nothing *. On midi sync the tape follows the bridge's clock, and a
  tempo that differs from the Field's records the take at the wrong speed and pitch *
- record to tape, from firmware 1.7.6 on *: CC 107 starts a recording on the selected track where the tape
  stands, on top of what is there *, and switches it on and off while the tape runs; a stop ends both *
- voices and words, only when a piece calls for them (most pieces do not, and nothing here assumes a
  vocal): speak_through_vocoder streams words the Mac synthesises into the Field's USB input as the
  vocoder's modulator while holding carrier chords (the human loads a vocoder preset and sets the
  input to usb audio; formant near 64 and a low waveform keep words intelligible, mix only blends in
  the dry voice); a spoken or sung WAV can become a sampler preset (author_sampler_preset) played as an
  instrument; stream_to_tape streams any WAV or spoken text into the Field's USB input for TE's external-audio
  recording procedure (input key toggled in tape mode, record + play; human_steps input_to_tape) or for the
  Field's own sampler; and vocals can be added outside the Field, mixed with the stem backups
- put any sound of the library into any slot *: load_sounds, with nobody at the device. The bridge opens the Field's
  file mode (MTP) for some seconds, in which the Field is silent; from firmware 1.7.3 on. The library holds every sound
  the bridge has met on the Field, and what it has made; the human adds preset files by putting them into its folder
- read what a slot holds, every knob as it stands *: soundcheck does it, and keep_sound saves a sound that you or
  the human have shaped, also a random one. So try things out: what is good can be kept, and what a slot held before
  is never lost
- make a sound with another engine, effect or LFO *: author_synth_preset, because no MIDI message changes those.
  Its knobs go as far as the Field's own (measured); a value beyond would make the Field take it for a plain sample *
- sample: turn any WAV, or a region cut from a recorded take, into a synth sampler preset * (a cut
  from a take played at its root, chromatically and through its loop) and load it the same way
  (get_guide("sampler") has the resampling loop and the limits)
- play into the sequencer the human has switched on and catch the notes it makes, which the Field sends
  back *: run_sequencer, then score_from_take turns a caught run into a score to edit and play on any sound.
  Arpeggio, tombola, endless and finger take held keys *, pattern runs by itself with HOLD lit *; of sketch
  only the sound can be had *. No MIDI message stores notes in one * (get_guide("sequencers"))

Long operations are jobs: a tool returns at once with a job_id when its work would take longer than
about 25 s (chat clients cut a tool call off near a minute). Poll job_status(job_id) every few
seconds; when status is done, its result is exactly what the direct call returns (take_id, analysis, wav).
While a job runs, other device calls are refused as busy; cancel_job stops one and releases its notes. Pass
wait=false to make any of them a job, wait=true to insist on waiting.

Analysis beyond the tools: every take and audition is a WAV (get_take gives its path) and the bridge's own
Python environment already has numpy, scipy, soundfile and its analysis module (op_bridge.analysis:
harmonic tracking, modulation rate, onsets, spectrograms): run `uv run --directory {REPO} python`
instead of building a separate environment.

What MIDI cannot do (the human does it on the device when you ask): choose engine/FX/LFO types
of the loaded sound (author_synth_preset makes another), load a factory preset that is not in the library, select the tape track to record on, lift/drop/split/join,
tape undo, load or make a tape and pick its style, change sync mode, start a mixdown, sample from an
input, select and enable a sequencer, turn its encoders or fill it with notes.

Recording to tape: the human selects the track, and the bridge does the rest (record_to_tape): it winds the
tape to a bar, starts and stops the recording, and times the notes by the tape's own clock, so that parts
recorded one after another line up within a millisecond *. A take is added to one that is there already *, so
the bridge listens first and records nothing over an earlier take unless layer=true asks for it. (With USB
audio in stereo it cannot see that: then it records, and says so.) It listens to the first four seconds of the part.
Before firmware 1.7.6, or when the Field sends no clock, the human also arms the recording (shift +
record); the first incoming note then starts it *. get_guide("tape") has every step of this, of audio from the Mac and of
words through the vocoder, and what their replies mean.
A song that exists as audio goes on through the USB input, in stereo (stream_to_tape): up to four stems of one length that
together are the mix, one call each with the same bar, from 2 on, at the song's tempo, T1 to T4 pressed in between *. Ask
the human at the beginning for all their hands have to do: a new tape, the input on (human_steps input_to_tape), then the tracks.

Listening: the Field's USB audio carries the tape tracks as stereo pairs (8-channel mode) or the
main mix plus the tracks (10-channel mode, set in system settings). The bridge records these while
playing and analyses them: which notes were heard, timing, level, clipping, spectral movement,
and a spectrogram image. The live synth appears on the currently selected track's pair. The master bus
(EQ, master effect, drive and output level) is on the main mix alone *: what set_master or
set_master_effect changed is heard in a take's main mix (main_mix_id), never on its own pair or on stems.

What the Field tells: its firmware *, the tempo of the clock it sends on beat match *, the keys somebody
plays and the notes of its sequencers *, and the start and stop of its tape *. The selected tape track
shows as a trace of noise on its USB channels *. get_status reads the firmware, the tempo and the track.
Its files tell which sound each slot holds and where its knobs stand *; reading them takes some seconds of silence,
so soundcheck, load_sounds and keep_sound do it, and nothing else. The Field does not tell its mode or the selected
slot *: get_status shows what the bridge last set, and changes by hand are unknown until set_device_state records
them or detect_mode guesses by ear. Name the sound you need (kind and slot in play and record_to_tape, kit_slot in
play_drums) rather than assuming the mode.

Effects, ten of them with named knobs: get_guide("effects"). Choosing sounds: get_guide("sounds"). Building a piece from
sections and parts: get_guide("arrangement"). Drums: get_guide("drums"). Sampler, sequencers and tape have their
own topics too.

Device limits measured: about 8 ms latency, velocity gives about 20 dB of range, eight voices with
oldest-note stealing on the engine tested (keep chords to six unless told otherwise), drum kits
answer on MIDI notes 53 and up (the Field's screen names 53 F2, an octave below its MIDI name F3),
notes are accepted only on the Field's configured MIDI channel.
"""



SAMPLER = """Sampling on the OP-1 field, and how the bridge does it.

The Field has two samplers. The synth sampler is chromatic and stereo: one sound of up to 6 seconds,
played from start, looped between loop in and loop out while a key is held, then played to the end.
T1 holds start, loop in, loop out, end; the shift page direction, fine tune, loop fade, gain; T2 to
T4 envelope, FX, LFO. The drum sampler holds one stereo bank of up to 20 seconds cut into 24 key
regions, MIDI 53 to 76 (F2 to E4 on the Field's screen), each with tuning, in/out points, play mode,
direction, pan, fade amount and gain. Both are AIFF-C preset files (16-bit 44.1 kHz PCM plus TE's JSON) the bridge writes.

Authoring from the computer:
- author_sampler_preset(wav_path, name, slot, root_note, region) turns any WAV on this Mac into a
  synth sampler preset. It goes into the library, and with slot onto the Field at once; later,
  load_sounds puts it into any slot. set_parameters shapes it live (engine1-4: start, loop in, loop
  out, end on the sampler; pitch, in, out, play mode of the active drum key).
- The resampling loop: play a sound (play, audition or run_sequencer) or
  record_to_tape a part; the take is the Field's USB audio; sample_from_take cuts a faded region of
  it into the session's samples folder; author_sampler_preset turns the cut into a sound. Level: the Field plays a sample at its recorded
  level (a -22 dBFS cut came out 16 dB quiet): cut with normalize_db=-1.0 or raise the gain; the
  tools warn below -6 dBFS.
- The Field's own sampling (input key, then shift + input to choose microphone, line in, FM radio,
  usb audio or ear, its own output) is a human action: human_steps sample_from_input,
  lift_tape_to_sampler, drop_sample_to_tape.

Units and limits, from the sampler files the Field wrote (docs/device.md):
- Synth sampler positions sit on a fixed 6.000 s timeline, not the file's length: knob = seconds /
  6 * 32767, so 32767 is frame 264,600 at 44.1 kHz and one unit is 0.1831 ms. Sources over 6 s are
  refused unless truncated (cut them with sample_from_take). The end marker is the last frame's
  index rounded up, like the Field's; the loop defaults to the whole sample.
- Drum positions use 2^31 for a 20 s bank, one frame being 2434.79 units; TE leaves 16 frames of
  silence between regions.
- root_note sets base_freq, the frequency of the key that plays the sample at recorded speed (C4 =
  261.6256 Hz; imports use A4 = 440 Hz); other keys play by frequency ratio.
- Shift page defaults are the Field's import defaults: direction 12000 (forward), fine tune 0, loop
  fade 0, gain 8192 (unity). Reverse (24576), the fine tune scale, gain above unity and loop=false
  are unverified; the tool lists them under derived.unverified.
- Names follow the Field's own (lowercase letters, digits, space, '-', '#', at most 12 characters;
  tools report changes). Every other value comes from a Field-written file, because the Field
  demotes a preset with out-of-range values to a plain sample.

The Field calls a sound by the name of the file it came in as, so what load_sounds puts there shows under its
name in the library. A file that the Field has demoted comes back with the engine sampler and no key where you
set one: load_sounds reads it back and says so. A preset of the Field's own marks its folder in original_folder.
"""

def engines_catalog() -> dict:
    return {"synth_engines": SYNTH_ENGINES, "fx": FX_TYPES, "lfo": LFO_TYPES, "lfo_shift": LFO_SHIFT,
            "envelope": ENVELOPE, "envelope_shift": ENVELOPE_SHIFT, "play_modes": list(PLAY_MODES),
            "drum_engines": {"drum": f"stereo drum sampler, 24 keys from MIDI note {DRUM_FIRST_NOTE} to {DRUM_LAST_NOTE} ({FIELD_KEYS} on the Field's screen), one 20 s stereo bank at 44.1 kHz: per-key sample region (start/end, 2^31 = 20 s), pitch, play mode (encoder values 4096/12288/20480; 12288 is TE's default, 20480 sits on the hi-hat keys), direction, pan (16384 centre; stacked A+B kits crossfade two mono sounds), gain (8192 unity)",
                             "dbox": f"dual oscillator drum synth, per key: {', '.join(DBOX_PARAMS[:4])}; shift page: {', '.join(DBOX_PARAMS[4:])} (dbox_data[24][8])"},
            "drum_encoders": {"drum": ["tuning", "in point", "out point", "play mode"], "drum_shift": ["direction", "panning", "fade amount", "gain"]},
            "drum_envelope": DRUM_ENVELOPE}


DRUMS_WORKFLOW = """

How to work with drums on the Field through this bridge.
1. soundcheck(), with which a song starts, gives every kit a map of what its 24 keys are; sounds("drum 2") shows all of one.
   What the human says of a key goes in with describe_kit_key. Kits hold far more than kick,
   snare and hats: shakers, brushes, toms, effects, vocal snips. Every key is usable in a pattern by role, by the name on
   the Field's screen (F2 ... E4) or by MIDI number (53 ... 76).
2. Write a grid document (above) without a kit_map: compile_drum_pattern(pattern, kit_slot) and play_drums(pattern, kit_slot)
   read the row names from the slot's saved map, and names_from in the result says where they came from. Check the grid,
   the key each row plays and the warnings, then play it and read the onset analysis (hits_heard, timing). Accents, ghosts
   and ratchets carry the feel; humanize a little. Label a key the player dislikes "AVOID ..." and patterns warn about it.
3. Accompaniment: read the seed or take you are playing to (tempo, feel, section lengths), match its tempo, and write the
   drum part to sit under it; record it with play_drums(to_tape=true) once the human has selected a track.
4. The Field's own sequencers play drums too: the human fills PATTERN or FINGER on the kit and starts it, and run_sequencer
   catches the beat, swing included, as a score of key numbers to play, vary or write out as a grid.
"""


ARRANGEMENT_WORKFLOW = """

Workflow: compile_arrangement to see the timeline and each part's length and problems; play_arrangement_part
for a rehearsal with record=true and read its analysis; then, one part at a time, ask the human to select
the part's track (human_steps select_track) and call play_arrangement_part with to_tape=true: the bridge loads the
part's sound, winds the tape and records it from `bar`, the same bar for every part. on_tape says whether it is there. Keep clips in beats relative to their section; reuse with {"as": "A"}; loop short clips.
"""

TAPE_GUIDE = """Onto the tape: a part, audio from the Mac, words through the vocoder. What each tool does step by step, and what
its reply means.

A PART: record_to_tape(score, kind, slot, bar)
All the human does is select the track; get_status shows which one is selected. The bridge sets the Field to the score's
tempo, winds the tape to `bar`, listens whether the track is free where the part begins, starts the recording, plays the score
in time with the tape, stops, and plays the first seconds back. Parts recorded one after another line up within a millisecond.
- on_tape says whether the part is there; found is null when the tape does not tell.
- A take is added to one that is already there and does not replace it. So nothing is recorded over an earlier take unless
  layer=true asks for it: have the human take the old one off first (human_steps tape_undo or tape_edit).
- With USB audio in stereo neither the track nor an earlier take on it can be seen: the part is recorded all the same, and
  track_not_seen says so (human_steps usb_audio_mode gives the bridge all ten channels).
- All of this takes firmware 1.7.6 and the Field's clock. Without them armed_by_hand says why, and the human has to select the
  track and arm the recording before each call (a client that shows forms asks for it, otherwise relay human_steps
  arm_recording): the first note then starts the recording where the tape stands, and no tempo change is sent, which would
  cancel the arm.
- play_drums, play_arrangement_part and speak_through_vocoder put their part on the tape the same way with to_tape=true, and a
  sequencer that is on is caught as in run_sequencer.

AUDIO FROM THE MAC: stream_to_tape(wav_path or text, bar)
A WAV (a finished song or one of its stems, any vocal, a rendered voice, a sample) or text the Mac speaks goes into the Field's
USB input while the tape records: dry, with no vocoder, and in stereo when the file is. No notes are played.
- The input is the human's: source usb audio, and the input key pressed while the Field is in tape mode (human_steps
  input_to_tape; a client that shows forms asks for it inside the call). An input switched on from the input screen or from
  synth mode feeds only the vocoder and the sampler. probe_usb_input tells whether the Field hears the Mac.
- start="record", the default: the bridge first sends a quiet chirp through the input and records nothing when it is not
  heard. Then it winds the tape, records on the selected track like record_to_tape, sends the audio so much earlier that its
  first sample is on the tape at `bar`, and stops. On bar 1, where the tape only begins to run, the audio lands 0.3 s after the
  bar: starts_on_tape_at_s says where. on_tape says whether it is there. That takes firmware 1.7.6 and the Field's clock.
- start="now", and start="record" without that firmware or clock: the human starts the recording (record held, play
  pressed) right before the call, and the audio streams at once.
- start="play" rehearses it against what is on the tape: the bridge sends tape play, waits count_in_beats at `tempo`
  (default: the Field's) and streams.
- A song goes on as up to four stems of one length that together are the mix: set the song's tempo (set_tempo), then one call
  for each stem with the same bar, from bar 2 on, and the human presses T1 to T4 between the calls. The stems then lie within a
  millisecond of each other. Ask the human at the beginning for all their hands have to do: a new tape, the input on, then
  the tracks.
- The USB return is kept as a take with the level heard and, for what streams at once, the lag between sent and heard audio,
  about 200 ms. speech_intelligibility on it gives STOI for spoken material; 0.94 was measured.
- Another dry route: author_sampler_preset from the WAV (6 s at most), loaded into a slot and played onto the tape.

WORDS THROUGH THE VOCODER: speak_through_vocoder(text or lines, chords)
The Mac synthesises the words offline and streams them into the Field's USB input as the modulator, while the bridge holds
carrier chords over MIDI and records the result. The human first loads a vocoder preset, sets the input source to usb audio and
switches the input on (human_steps vocoder_setup).
- A recipe measured on the owner's Field: input at middle gain; waveform 0, formant 64, bands 120, mix 0 (mix only blends in
  the dry voice); a carrier of three or four notes with a low note around Bb2 to F3, velocity about 90.
- With hold_chords a repeated chord is held rather than struck again, and the last chord holds to the end.
- The result carries an STOI intelligibility score: 0.75 is clear, below 0.5 is mush. speech_intelligibility scores a take
  again, also against another speech file, and is the measure that ranks vocoder settings reliably.
- on_beat_error_ms is how late the words arrived against their beats once the latency from the Mac to the Field was taken
  off: input_latency_ms, measured as 100 ms through the vocoder and 200 ms on the dry input path.
- list_voices names the Mac's voices. A piece needs no vocal: the overview lists the other routes for one.
"""


SOUNDS_GUIDE = """Sounds: which there are, what each is good for, how to choose, and how to make one.

1. Start every song with soundcheck(): it reads off the Field what the slots hold now, every knob as it stands, because the human
   loads other sounds and turns knobs. That takes ten seconds for all sixteen, in which the Field is silent and shows its connect
   screen. Sounds the library does not have come into it. Only a sound that nobody has listened to is played, which takes half a
   minute each: a synth sound for 20 s, a kit's 24 keys. The Mac measures what it can do, and when a Google key is saved Gemini
   says what it resembles and is good for, and which drum each key is (one to two cents a sound, ten at most). All of it stays
   with the sound, and the recording can be heard and looked at under its id. It needs the tape to stand and no sequencer to run;
   the sound that was selected is selected again afterwards. Name the slots when you need only some:
   soundcheck(["synth 3", "drum 2"]). play=false only reads them: for a look at what is loaded, or while the human loads eight
   presets after another for the library.
2. You are not limited to the sixteen. sounds() lists the library in one line each, sounds(find="warm bass") describes what
   fits, sounds("mystic") says everything about one, and load_sounds({"synth 3": "mystic", "drum 2": "vinyl"}) puts them into
   slots, in about ten seconds and without the human. Do it once, before the first take: it silences the Field. What a slot held
   goes into the library first, so load_sounds with `before` from the reply undoes it. In the order to believe it, a sound has:
   human: what the human said of it. measured, and how_to_write: does it play chords, how fast does it speak, how long does it
   ring, where on the keyboard is it good, how dark or bright is it there. a_model_heard: what Gemini heard, when a key is saved:
   what it resembles, its character, what it is good for, and which drum each key is; believe_it says how far to go by it.
   The library knows the sounds that have once been in a slot or in a folder of the human's on the Field, and what was made here. One
   that says "nobody has listened to it yet" is a name and an engine: soundcheck(sounds=["afterglow", "suitcase"]) listens to it in
   a borrowed slot, half a minute each. Factory presets that are not in it, the human has to load once (human_steps load_preset).
3. Choose for the song. One part per low band: a bass and a kick, not two basses. Chords need a sound that plays chords; a bass or
   a lead may play one note at a time. Short notes need a sound that speaks fast, long ones a sound that holds. A part lives inside
   its sound's good octaves. Where two parts share a band, move one by an octave or take another sound; even
   out levels with velocity or set_mixer. When two or three sounds are close, play the part itself on each,
   play(score, kind="synth", slot=3), and let the human pick.
4. Write for the sound: sounds("synth 3") says how under how_to_write. validate_score, play and record_to_tape say under fit
   what in a part will not work on its sound, the arrangement tools under warnings, and compile_arrangement under together which
   parts get in each other's way. These are measurements, and the ear of the human decides.
5. When no sound fits, make one, the quickest way first:
   - shape one that is near: select_sound, set_parameters, audition; then keep_sound("synth 3", "dub bass") saves every knob.
   - let the Field roll the dice: sound_search("synth 5", "a round bass for slow dub", "dub bass"). Gemini listens to the rolls and the
     best go into the library; the slot gets its own sound back. The engine stays, so start from a slot whose engine can do it.
   - another engine, effect or LFO: author_synth_preset("dub bass", engine="dsynth", slot="synth 3", fx="mother", knobs=[...]).
     Where a loaded sound already has the engine and the effect, the first way is quicker. Its voice.play_mode (poly, mono,
     legato, unison) is written with the values read off the Field's presets, and none has been heard yet. A name is written as
     the Field writes names: lowercase letters, digits, space, '-' and '#', 12 characters; name_truncated says when it was changed.
   - your own audio: author_sampler_preset (get_guide("sampler")).
   When the human has shaped a sound at the device, offer keep_sound: until then it lives in its slot only.
6. What the human says about a sound goes in with describe_sound("synth 3", words), as they said it. It stays with the sound. A slot
   that shows variant_of holds a library sound with some knobs turned; what is known of that sound mostly holds for it.
- A sampler has a root note and keeps its character within an octave of it (a Rhodes sample rooted at C5 played at C3 is a slowed,
  muddy drone); synthesis engines pitch every note. play_arrangement_part moves a part by octaves into the range of its
  sound={"kind","slot"} when it has to (auto_transpose); play and record_to_tape send a score as written. Keep fundamentals
  between C1 and C7.
- Drums: Gemini names about six keys of seven right, so write with its names, and do not make the human go through every kit. What
  they correct is kept with describe_kit_key; others_right=true confirms the rest of a kit they have gone through. A pattern
  finds a key by its name: SH is the shaker.
- Two routes in TE's documents that nobody has tried through the bridge, so test one with the human before building
  on it. A patch whose LFO is the midi type takes CC 1, 2, 3 and 4 as four modulation inputs, each sent to a
  parameter the human picks on the LFO's shift page: that reaches parameters no other CC does (put them in a
  score's automation as param midi_lfo1 to midi_lfo4). With a drum kit loaded, CC 46 to 49 set the pitch, in point, out point
  and play mode of the ACTIVE key, the last one played, so play the key first; CC 50 to 53 are the kit's envelope
  (attack, gain, release, smooth).
"""


QUICKSTART = """Quickstart: a piece on the Field in five moves (about a minute of reading; the other guides are on demand).

1. get_status: is the Field connected, which mode (freeform or guided) and constraints, what the bridge last
   set (slots, tempo), any running job. Read get_guide("score") before writing notes. Ask the human for nothing yet.
   A seed (capture_seed: what they played for you) comes first: build on its chords, key and tempo.
2. Choose the sounds for this song: soundcheck() reads what the sixteen slots hold now and says what each sound is good for and
   how to write for it. Do it for every song, because the human changes the sounds. The library has more: sounds(find="...")
   searches it, and load_sounds puts what the song needs into slots, all in one call before the first take. Play a part on the two
   or three sounds that fit best when it is not clear. When none does, shape one and keep_sound it (get_guide("sounds")).
3. Write each part as a score, drums as a grid (get_guide("drums")), the song as an arrangement when it has
   sections (get_guide("arrangement")). Rehearse with play or play_arrangement_part (record=true) and read the
   analysis: notes_heard, timing, peak and clipping, spectral movement; measure_take for bass, pitch or
   movement questions; view_spectrogram(id, log_frequency=true) to see the low end.
4. Record track by track, every part from the same bar: ask the human to select the track (human_steps("select_track")),
   then record_to_tape with the sound it is for (kind, slot), play_arrangement_part(to_tape=true) or
   play_drums(to_tape=true); on_tape in the reply says whether the part is there. Anything over 25 s comes back as a job:
   poll job_status until done. When four tracks are not enough, the human merges them (human_steps("tape_bounce")).
   For an arpeggio, a tombola or a pattern they switch the sequencer on, and run_sequencer catches what it makes.
   A song that was mixed on the Mac goes onto the tape too: stream_to_tape with its stems, one track each, all from bar 2.
5. Balance the tracks with set_mixer, then shape the whole with set_master (EQ, drive, the master effect): one change
   at a time, and listen to the main mix after each (a take's main_mix_id, in 10-channel USB mode), because stems and
   a take's own pair have none of the master bus. Keep stems and the main mix with backup_tape, and stop. Words are
   optional: a piece needs no vocal, and when it wants one the overview lists the routes (vocoder is one of them).

Rules of thumb: one device call at a time (a busy device says so; wait or cancel_job); live edits stay on a slot until
revert_sound, and keep_sound saves them; the device and manual guides are long, open them for a specific question.
"""


LISTENING_GUIDE = """LISTENING
You cannot hear. What tells you how the Field sounds, the surest first:
1. The human's ears. Ask. What they say about a sound or a drum key is kept with it (describe_sound, describe_kit_key) and
   outranks everything below.
2. Measurements. Every take says which notes came out and when. soundcheck lets each sound play one test and measures what it can
   do: chords or one note at a time, how fast it speaks, how long it rings, where on the keyboard it is good. sounds("synth 3") shows it.
   measure_take has more numbers for any recording.
3. Pictures. view_spectrogram shows a recording as a person would look at it.
4. A listening model. It has words for what nobody can measure: what a sound resembles, its character, what a drum key is,
   whether a mix does what it should. One opinion.

A SOUND OR A KIT: soundcheck()
When a Google key is saved, Gemini listens to every sound once: to those no model has described yet. hear=true asks it again,
hear=false keeps the recordings on this Mac. It gets the recording and nothing else, no name and no number, because it repeats
what it is told. Its words go onto the sound's card, apart from what was measured, and go with the sound to another slot.
What they are worth, from the owner's Field on 2026-12-22 (gemini-4-carbon, the best of six and the one soundcheck asks): the
owner agreed with 7 of its 8 descriptions of synth sounds, it named 50 of the 59 drum keys the owner has labelled, where the
bridge's own classifier has 31 right, and it said nearly the same when asked again. But with the chord cut out of the
recording it still reported one in 6 of 8. So believe it about character, never about what a sound can do: that is measured.
Keep what the human says to a description (describe_sound, describe_kit_key), but do not make them go through every sound.

A MIX: listen_to_take(id, backend="gemini", intent="the new bass carries the chords and leaves the kick free")
For a take recorded over other tracks, or the -all file of a backup_tape. The model gets the main mix, your intent and
what plays on each track, but not what was measured, and names at most three problems, each with its time and one change.
No model passed our test on mixes: of four faults put into the owner's songs the best named two, three of the four asked did not
notice a main mix clipped by 12 dB, and three found fault with mixes nobody had touched. So go by measured, which is right about
levels, a buried part and a main mix at full scale, and turn what the model says into a question to the human. Change one
thing, record again, and let them compare.

ANY OTHER QUESTION: listen_to_take(id, question="...")
A take, audition, seed, sample cut or backup stem by its id, or the path of a WAV (under OP_BRIDGE_HOME only when the server is
confined; get_status says). 1 to 30 seconds, one concrete question. Name no instruments it could tick off: that made models
invent them. A job by default: poll job_status, and cancel_job stops the model. The model hears 16 kHz mono, so nothing about
stereo or treble above 8 kHz; channels (1-based) picks others than the first pair, which on a 10-channel recording is the
Field's main mix. It plays, records and changes nothing and does not touch the Field. It saves the excerpt and a review with the
source's timestamps, measured levels and the model's observations, which can be wrong: it cannot verify exact chords, notes,
BPM or whether something is good, so compare stems and variants and put what it says beside the measurements. A request is
never sent twice by itself. max_tokens is 64 to 768 locally (256 when not given) and 256 to 4096 for Gemini, thinking
included (2048 when not given, 4096 with intent).

GOOGLE (backend="gemini", and soundcheck)
Sends the recording and the question to Google with the human's own key; usually one to two cents, ten at most. listen_to_take
only with recordings the human wants to share; a soundcheck holds nothing but test notes. get_status says under listeners whether a key is saved, without asking Google. usable=false marks an answer that was
blocked or cut off; a review also has the usage, and estimated_cost is from published prices, not a bill. Cancelling closes the
connection on this side, and Google may still bill a request it has received. get_status lists the Gemini models under listeners.

LOCAL (backend="local", the default of listen_to_take)
Qwen2-Audio on this Mac, offline and free, when it is installed (python3 adapters/qwen_audio/setup.py: Apple Silicon, 6.6 GB). It
tells broad timbres apart, and invented drums in a mix that had none. It judges no mix, and soundcheck does not ask it.

"""


def repo_dir() -> str:
    """The checkout this package runs from (src/op_bridge/knowledge.py -> repo root)."""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def guide(topic: str = "overview") -> str:
    if topic == "overview":
        return OVERVIEW.replace("{REPO}", repo_dir())
    if topic == "arrangement":
        from .arrangement import __doc__ as ARR
        return ARR + ARRANGEMENT_WORKFLOW
    if topic == "effects":
        from .effects import guide as fx_guide
        return fx_guide()
    if topic == "drums":
        from .drums import DRUM_GUIDE
        return DRUM_GUIDE + DRUMS_WORKFLOW
    if topic == "midi":
        p = _reference("midi-reference-fw1.7.0.txt")
        return _read(p) if os.path.exists(p) else MIDI_MISSING
    if topic == "manual":
        p = manual_path()
        return _read(p) if os.path.exists(p) else MANUAL_MISSING
    if topic == "device":
        return device_brief() or DEVICE_BRIEF_MISSING
    return {"quickstart": QUICKSTART, "listening": LISTENING_GUIDE, "score": SCORE_GUIDE, "sampler": SAMPLER, "sequencers": SEQUENCER_GUIDE, "sounds": SOUNDS_GUIDE, "tape": TAPE_GUIDE}[topic]


def device_brief() -> str | None:
    """The text of docs/device.md: the copy a wheel ships inside the package first, then the checkout's file; None when
    neither exists."""
    packaged = PACKAGE_DOCS.joinpath("device.md")
    if packaged.is_file():
        return packaged.read_bytes().decode("utf-8", errors="replace")
    p = os.path.join(repo_dir(), "docs", "device.md")
    return _read(p) if os.path.exists(p) else None


def _read(path: str) -> str:
    with open(path, encoding="utf-8", errors="replace") as fh:
        return fh.read()


def _reference(name: str) -> str:
    """Where a document of Teenage Engineering's that the user added lives: docs/reference of the checkout, or the folder
    "reference" of OP_BRIDGE_HOME, which an installed copy without a checkout can use. The first of them when it is in neither."""
    places = [os.path.join(REFERENCE_DIR, name), os.path.join(session.HOME, "reference", name)]
    return next((p for p in places if os.path.exists(p)), places[0])


def manual_path() -> str:
    """The local copy of the user guide's text, if the user added one."""
    return _reference("op-1-field-user-guide-fw1.7.txt")


def _plain(text: str) -> str:
    """Text as somebody would type it: the PDF's ligatures as letters, its dashes and quotes as plain ones, words broken at the
    end of a line whole again, line breaks as spaces."""
    text = re.sub("[\u2010-\u2015]", "-", re.sub("[\u2018\u2019]", "'", unicodedata.normalize("NFKC", text)))
    return " ".join(re.sub(r"(\w)-\n\s*(\w)", r"\1\2", text).split())


def _manual_pages(text: str) -> list[tuple[int, str]]:
    parts = re.split(r"^===== PAGE (\d+) =====$", text, flags=re.M)
    return [(int(n), body.strip()) for n, body in zip(parts[1::2], parts[2::2])]


def _sections(topic: str, text: str) -> list[tuple[int, str, str]]:
    """The numbered parts of a long guide as (number, title, text): the device brief's sections, the manual's pages."""
    if topic == "manual":
        return [(n, _plain(body)[:60], body) for n, body in _manual_pages(text)]
    if topic == "device":
        return [(int(m[1]), m[2].strip(), m[0].strip()) for m in re.finditer(r"^## (\d+)\. (.*?)$.*?(?=^## |\Z)", text, flags=re.M | re.S)]
    return []


def guide_part(topic: str, section: int | None = None) -> str:
    """A guide as the get_guide tool serves it. The device brief and the manual run to some 12,000 tokens each, so without a
    section they give their contents, and with one that section or page. Every other guide is short and comes whole."""
    text = guide(topic)
    parts = _sections(topic, text)
    if not parts:
        return text
    if section is not None:
        found = [body for n, _, body in parts if n == section]
        if not found:
            raise ValueError(f"{topic} has sections {parts[0][0]} to {parts[-1][0]}, not {section}")
        return found[0]
    if topic == "manual":
        head = "Teenage Engineering's user guide. search_manual finds the page for a word or phrase. How each page starts:"
    else:
        head = text[:text.index("\n## ")].strip()
    return "\n".join([head, "", f'{len(text)} characters in {len(parts)} parts; read one with get_guide("{topic}", section=n):', "",
                      *(f"{n}. {title}" for n, title, _ in parts)])


# What a question is made of rather than about; a page need not have these words.
_QUESTION_WORDS = set("a an the i my me we you your it its this that these is are was be do does did can could should will would how what when where which why who "
                      "to in into on of for from with at by as and or if there".split())


def _in_text(*words: str) -> str:
    """A pattern for words in a row, with a space, a hyphen or a line end between them ("count-in" is also "count in"). It starts at
    the start of a word, and a short last word is whole: "cut" is in "cutoff", but "eq" is not in "sequencer", nor "t1" in "t12"."""
    return r"\b" + r"[\s-]*".join(map(re.escape, words)) + (r"\b" if len(words[-1]) < 3 else "")


def manual_search(query: str, context: int = 400, limit: int = 6) -> str:
    """Passages of the manual with their page numbers: where the phrase stands, across line breaks and typeset letters, or, when it
    stands nowhere, the pages that have all the words it is about, those that say them most often first."""
    p = manual_path()
    if not os.path.exists(p):
        return MANUAL_MISSING
    q = _plain(query).lower()
    words = re.findall(r"[\w'#]+", q)
    if not words:
        raise ValueError("give a word or a phrase to look for")
    phrase = _in_text(*(w for w in re.split(r"[\s-]+", q) if w))
    pages = [(n, _plain(body)) for n, body in _manual_pages(_read(p))]
    hits, lead = [], ""
    for n, body in pages:
        shown = 0
        for m in re.finditer(phrase, body, re.I):
            if m.start() >= shown:                      # a second place inside the passage before it is already shown
                hits.append((n, body[max(0, m.start() - context // 2): m.start() + context]))
                shown = m.start() + context
    if not hits:
        words = [w for w in words if w not in _QUESTION_WORDS] or words
        found = []
        for n, body in pages:
            at = [[m.start() for m in re.finditer(_in_text(w), body, re.I)] for w in words]
            if all(at):
                first = min(places[0] for places in at)
                found.append((-sum(map(len, at)), n, body[max(0, first - context // 2): first + context]))
        hits = [(n, passage) for _, n, passage in sorted(found)]
        lead = f"no page has {query!r} as a phrase; these have {' and '.join(map(repr, dict.fromkeys(words)))}, the ones that say it most often first:\n\n"
    if not hits:
        return f"no match for {query!r} in the manual"
    more = sorted({n for n, _ in hits[limit:]})
    return lead + "\n\n".join(f"[page {n}] ...{passage}..." for n, passage in hits[:limit]) + (f"\n\nalso on page {', '.join(map(str, more))}" if more else "")
