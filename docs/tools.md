# Tools and capabilities

op-bridge exposes **58 MCP tools**, four resource templates (`opbridge://guide/{topic}`, the same
text as `get_guide`, and `opbridge://takes/{id}.json`, `.png` and `.wav`: a take's record, spectrogram
and audio) and one prompt (`make_a_track`). Every client sees the same surface. The server carries
its own instructions, so a new session needs no preamble: the model starts with
`get_guide("quickstart")` and `get_status`.

The schemas carry the limits (slot 1-8, kind `synth` or `drum`, the score format with every field
described, once, in `play`: the other tools that take a score check it the same way and say what is wrong; the tape actions, the effect names), so a wrong value is refused with the allowed ones
before anything reaches the device, and so is an argument or a score field that does not exist (a tool that takes no
arguments ignores what it is given). The tool list never changes while the server runs and says so
with an hour-long cache hint; resource reads carry a five-minute private one.

The authoritative descriptions are the docstrings in [`src/op_bridge/server.py`](../src/op_bridge/server.py);
this page summarises them.

Many clients send the whole tool list to the model with every request, so its size is kept under a budget
(74,500 characters, about 18,500 tokens; `tests/test_mcp_protocol.py` fails when the list outgrows it). A
description says what a tool does, what it takes and what comes back, in 1,200 characters at most. How to use it
well and what was measured on the way are in the guide the description names. A tool publishes an output schema
only when the schema names a field of the result; the results themselves are structured either way.

- [What the model can do](#what-the-model-can-do)
- [Tool reference](#tool-reference)
- [Guides the model reads](#guides-the-model-reads)

## What the model can do

- **Any sound in any slot**: a library holds every sound the bridge has met on the Field, every one it has made, and the preset files
  you put into its folder. `load_sounds` puts up to sixteen of them into slots in one go, in seconds and with nobody at the device,
  over the file mode that TE's Field Kit uses. What a slot held is in the library before anything replaces it, with every knob you had
  turned, so it can be undone.
- **Making sounds**: turn every encoder of a loaded sound (engine, envelope, FX, LFO) and `keep_sound` the result; let the Field
  randomize while Gemini listens for what you asked for (`sound_search`); or choose the engine, effect, LFO, play mode and glide,
  which no MIDI message reaches, with `author_synth_preset`. How far each encoder goes was measured on a real Field, because it plays
  a preset with a value beyond as a plain sample.
- **Playing**: scores with velocity, timing feel, CC automation, pitch bend and sustain, sent with
  MIDI clock. Every take is recorded from the Field's USB audio and analysed: which notes were
  heard, timing, level, clipping, spectral movement, plus a spectrogram image the model can view.
  `measure_take` goes deeper on any take (band levels from sub to air, a pitch track with vibrato,
  harmonic levels, periodic movement, onsets) and `view_spectrogram(id, log_frequency=true)` shows
  the low end.
- **Tape and mix**: transport, loop points, per-track level/pan/mute, master EQ, master FX, drive.
  To record a part the human only selects the track. The bridge winds the tape, starts the recording, times the
  notes by the tape's own clock and checks afterwards that the part is there. This takes firmware 1.7.6; before
  that the human also arms the recording, and the first note starts it.
- **A listening model** (optional): once you have saved a Google key, Gemini hears the soundcheck of every sound that is new and says
  what it resembles, what it suits and what each drum key is. On request it also judges a mix by what it is meant to do. Its words stand beside the
  measurements, and only once the model has passed a test on your own sounds. A local Qwen2-Audio answers questions
  offline. See [listening.md](listening.md).
- **Sampler**: turn any WAV, or a region cut from a recorded take (`sample_from_take`), into a
  synth sampler preset (`author_sampler_preset`, 6 s, positions on the Field's fixed 6 s timeline):
  play a sound, record it, cut it, load it as an instrument.
  Sampling from the Field's inputs stays a human action with exact key presses in `human_steps`.
- **Sequencers**: the human switches one on and fills it; `run_sequencer` plays chords or keys into it, or
  only listens to one that runs by itself, and catches every note it makes, because the Field sends them back.
  `score_from_take` turns a caught run, or what the human played in a seed, into a score to cut, straighten,
  transpose and play on any sound. Sketch alone gives sound but no notes. No MIDI message stores notes in a
  sequencer. `list_sequencers` and `get_guide("sequencers")` say what each did on the real Field.
- **Drums**: a grid notation the model writes from any step diagram (accents, ghosts, ratchets, swing,
  chained sections), kit maps that label all 24 keys of a kit from their audio with human corrections and
  follow the kit when the human picks it for another slot, and beats played on the Field or recorded to tape.
- **Knowing the sounds**: every sound has a card, kept with the sound and not with its slot: what you said about it, what a
  soundcheck measured, what Gemini heard, and what its preset file says. A song starts with `soundcheck`: it reads off the Field what
  the sixteen slots hold now, every knob as it stands, in about ten seconds. Only a sound that nobody has listened to plays, the
  same 20 s test for each, which measures whether it plays chords, how fast it speaks, how long it rings, and where on the keyboard
  it is good and how bright it is there. `sounds` lists the slots and the library and searches it by words. A score is checked against
  the sound it is for, and the parts of an arrangement against each other.
- **Arrangement**: a node graph of sections, parts (a clip per section: score, drum pattern, chords,
  reuse, rest), automation and edges; compiled to one score per part and recorded track by track.
- **A finished song on the tape**: `stream_to_tape` puts a mix, or up to four stems that together are the mix, onto the tape in
  stereo. One call for each stem, all from the same bar; the human presses T1 to T4 in between, and the stems lie within a
  millisecond of each other. Nothing is recorded when the Field does not hear the Mac.
- **Voices, when wanted**: `speak_through_vocoder` places spoken lines on the beat grid, holds carrier
  chords, can send clock and record straight to tape, and scores the result with STOI
  (`speech_intelligibility` does the same for any take against its speech). Nothing assumes a vocal:
  `stream_to_tape` puts any WAV or spoken text on a track dry through the USB input (the human toggles the
  input key in tape mode, the bridge records), a sung or spoken WAV can become a
  sampler preset, or vocals can be mixed with the stems outside the Field.
- **Seeds**: capture what the player plays on the Field (chords, progression, key and tempo
  guesses, encoder moves, the audio) and build on it.
- **Backups**: play the tape and capture all USB channels as stems; in the Field's 10-channel
  USB mode the main mix is captured too, with the master EQ, effect and drive that the stems lack.
- **Long operations are jobs**: a take, tape recording, arrangement part, drum pattern, vocoder line,
  tape backup or seed capture longer than about 25 s returns a `job_id` at once (chat clients cut a
  tool call off near a minute); `job_status` reports progress and then the same result a direct call
  gives, `cancel_job` stops it and releases the notes, and other device calls are refused as busy
  meanwhile. A call the client waits for stops the same way when the client cancels it. `wait=false` forces a job, `wait=true` insists on waiting. The threshold is
  `OP_BRIDGE_SYNC_LIMIT` (seconds, default 25).
- **Two modes**: `freeform` (every tool) and `guided` (the human owns settings and sets
  constraints: key, tempo, polyphony, allowed slots, which parameter groups the model may touch).
  The model can only tighten constraints; the human loosens them with the CLI ([setup.md](setup.md#modes-and-constraints)).

## Tool reference

"Device" means the call talks to the Field over USB MIDI and/or USB audio. "Job" means the call
returns a `job_id` when the work is expected to take longer than the sync limit. "Asks" means that
in a client with MCP elicitation (forms) the tool puts its hand step to the human itself, with the
key presses from `human_steps`, and stops if they decline; in any other client the tool runs as
before and the model relays `human_steps`.

<details open>
<summary><b>Status, knowledge and session</b> (10)</summary>

| Tool | What it does |
|---|---|
| `get_status` | Connection state, the Field's firmware and, while it sends clock, its tempo, USB audio layout, mode and constraints, what the bridge last set, running jobs, session contents, how much is known about the sounds, and listener status. Called first. |
| `get_guide` | Reference text by topic (see [below](#guides-the-model-reads)); the two long ones come as contents, then by section. |
| `search_manual` | Searches TE's user guide for a phrase, or for pages with all its words, with page numbers, if you added a local copy ([docs/reference](reference/README.md)); otherwise says how to add it. |
| `human_steps` | Exact key presses for what only the human can do: select a tape track, USB audio mode, MIDI settings, sampling, sequencer setup, effect toggle, load a factory preset, and more. |
| `list_engines` | Synth engines, FX and LFOs with what each of the four encoders does, the sounds of the library by engine, and the effects and LFOs a new sound can have. |
| `list_sessions` / `use_session` | List sessions on disk; switch to or create one. |
| `set_constraints` | Tighten the guided-mode constraints. Never loosens them. |
| `set_device_state` | Tell the bridge what the human changed by hand: mode, slot, master effect type, or the tempo when `get_status` could not read it. |
| `detect_mode` | Device. Guess synth vs drum mode by ear from two adjacent keys; reported as a guess with its evidence. |

</details>

<details>
<summary><b>Sounds and effects</b> (17)</summary>

| Tool | What it does |
|---|---|
| `sounds` | What each slot holds and every sound of the library in one line; with `find`, the ones that fit your words; with `name`, everything about one: what the human said, how to write for it, its measurements, effect and, for a kit, every key. |
| `soundcheck` | Device, job. The start of every song: read off the Field what the slots hold now, and listen to the sounds nobody has listened to, with a test of 20 s each or a kit's 24 keys; with a Google key saved Gemini describes them. `slots` names some, `sounds` listens to sounds of the library that are in no slot, `again=true` repeats the test, `hear=false` sends nothing to Google, `play=false` only reads the slots. |
| `load_sounds` | Device, job. Put sounds of the library into slots, up to all sixteen, without anybody at the device, and read them back. What was there is kept in the library first. |
| `keep_sound` | Device. Save the sound in a slot as it is right now, every knob, into the library under a name. |
| `sound_search` | Device, job. Randomize a slot again and again, have Gemini say how near each roll comes to what was asked for, and keep the best in the library; the slot gets its own sound back. |
| `author_synth_preset` | Make a synth sound with an engine, effect or LFO of your choice, starting from a factory preset or any sound of the library: knobs, envelope and `voice` (play mode, portamento, bend range, volume). With `slot` (like "synth 3") it is loaded at once. |
| `author_sampler_preset` | Make a synth sampler sound from any WAV of up to 6 s, with root note and region; FX, LFO, envelope and `voice` as above. |
| `remove_sound` | Take a sound the bridge has made or set aside out of the library; its file goes into `library/removed/`. |
| `describe_sound` | Keep words about a sound; they stay with it, whatever slot it is in. |
| `select_sound` | Device. Select synth or drum slot 1-8 (program change). |
| `set_parameters` | Device. Turn encoders of the loaded sound by name (engine, envelope, FX, LFO), 0-127. Also the tape record level and the metronome level. `octave` is a step: below 64 one down, 64 or more one up. |
| `randomize_sound` | Device. CC 62, like shift + drop; `keep_sound` saves the roll, `revert_sound` brings the saved preset back. |
| `revert_sound` | Device. Bring the loaded sound back to its saved preset, also after `randomize_sound` (CC 63, firmware 1.7.6). |
| `audition` | Device. Play a note, a chord or, on a kit, keys by role or name while recording; returns level, brightness, attack, release, latency, notes heard and a spectrogram id. |
| `set_effect` | Device. Turn the effect of the loaded sound by knob name, or by position `"1"` to `"4"` when the type is unknown; the fazer also takes a rate in Hz. With `kind` and `slot` that sound is loaded first. Another effect, or this one on or off, takes `author_synth_preset`. |
| `set_master_effect` | Device, asks. Turn the master effect by knob name; when the type is unknown it asks the human which effect the mixer's T3 page shows and remembers the answer. Heard on the main mix alone, and not recorded to tape. |
| `sample_from_take` | Cut a faded, optionally normalised region of a take into the session's `samples/`. |

</details>

<details>
<summary><b>Playing and recording</b> (4)</summary>

| Tool | What it does |
|---|---|
| `validate_score` | Check a score's format, then the Field's limits and the session constraints, without playing it. |
| `play` | Device, job. Play a score on the loaded sound; with `record=true` capture, analyse and save the take. |
| `record_to_tape` | Device, job, asks. Record a part on the selected tape track from a given bar, in time with the tape, and check that it is there. |
| `panic` | Device. Stops whatever plays, a take or a background job too, then all notes off, pedal up and pitch bend centred on every channel. |

</details>

<details>
<summary><b>Takes and analysis</b> (7)</summary>

| Tool | What it does |
|---|---|
| `list_takes` / `get_take` | The session's newest takes, auditions included, with their audio length: 30 unless `limit` says otherwise (200 at most), one `kind` only when asked, and `total` counts the rest. `kind="seed"` lists what the human played instead. The full record of one take (score and analysis) or seed (everything captured). |
| `view_spectrogram` | The spectrogram image of a take, audition or seed; `log_frequency=true` draws it from 30 Hz. A sample cut, a backup stem or a main mix, named by its file stem, is drawn when asked for. |
| `hear_take` | An excerpt of a take's audio as an MCP audio block for clients and models that take audio input: a mono MP3 at 64 kbit/s, about 13 s at most, which is what fits in one answer in Claude (150,000 characters), with a line of text that says which part it is and where to go on. `format="wav"` sends 16-bit WAV with the channels apart, 30 s at most and about 25 times the size; the whole file, up to 100 MB or almost five minutes, is the resource `opbridge://takes/{id}.wav`. |
| `measure_take` | Band levels, pitch track from E1 up with the vibrato of the longest note, harmonic levels, periodic movement, onsets, for a take, audition, seed, sample cut or backup stem by id. |
| `speech_intelligibility` | STOI (0-1) of a vocoder or vocal take against the speech that was sent. |
| `listen_to_take` | Job. Ask an audio model about 1-30 s of a saved take, seed, sample cut or backup stem, or with `intent` whether a mix does what it should. Local by default; Google only with `backend="gemini"`. |

</details>

<details>
<summary><b>Tape, mixer and master</b> (5)</summary>

| Tool | What it does |
|---|---|
| `tape` | Device. Transport: play, stop, start, end, bars, loop points. |
| `set_tempo` | Device. Set the Field's tempo (CC 80, 40-180 BPM in the device's steps). |
| `set_mixer` | Device. Tape track 1-4 volume, pan, mute. The USB pairs come after the mixer, so takes and backup stems carry them; nothing reads them back. |
| `set_master` | Device. Master EQ, drive and its release, left and right output levels, master FX encoders. Heard on a take's main mix alone (10-channel USB mode), not on its own pair, on stems or on the tape; nothing reads the values back. |
| `backup_tape` | Device, job. Play the tape and record every USB channel, then split into stems, which have the mixer's levels, pans and mutes, and the main mix, which has the master bus as well. |

</details>

<details>
<summary><b>Drums</b> (3)</summary>

| Tool | What it does |
|---|---|
| `compile_drum_pattern` | Validate a drum grid and return an ASCII grid, problems, and the compiled score. |
| `play_drums` | Device, job, asks when `to_tape`. Play a grid on a kit (or to tape); hits are checked by onset, not pitch. |
| `describe_kit_key` | Label one key, or confirm all others at once (`others_right=true`). The human's names outrank a model's, and those the classifier's. |

</details>

<details>
<summary><b>Sequencers, seeds and arrangement</b> (6)</summary>

| Tool | What it does |
|---|---|
| `list_sequencers` | The seven sequencers, how a hand fills each, and what it did when the bridge played into it. |
| `run_sequencer` | Device, job. Play chords into the sequencer that is switched on, or only listen to it, and catch the notes it makes as a score. |
| `score_from_take` | A score of the notes a sequencer made in a take or the human played in a seed: cut, put on a grid, transposed. |
| `capture_seed` | Device, job. Listen while the human plays: notes, chords, progression, key and tempo guesses, audio. |
| `compile_arrangement` | Compile a node graph of sections, parts and automation into one score per part. |
| `play_arrangement_part` | Device, job, asks when `to_tape`. Play or record one part on its sound, moved by octaves into the range of that sound where it has to be. |

</details>

<details>
<summary><b>Voice and USB audio input</b> (4)</summary>

| Tool | What it does |
|---|---|
| `list_voices` | Voices the Mac's built-in speech engine offers (offline), all or those of one language. |
| `speak_through_vocoder` | Device, job, asks when `to_tape`. Stream synthesised speech into the Field's USB input while holding carrier chords; reports STOI and on-beat error. |
| `stream_to_tape` | Device, job, asks. Stream a WAV (a song, its stems, a voice) or spoken text into the Field's USB input, dry and in stereo, and record it on the tape exactly from a given bar; `start="play"` rehearses it against what is there. |
| `probe_usb_input` | Device. Send a test tone into the USB input and check it comes back. |

</details>

<details>
<summary><b>Background jobs</b> (2)</summary>

| Tool | What it does |
|---|---|
| `job_status` | Status, stage, elapsed and remaining seconds, and when done the result a direct call would have returned. Without a `job_id`: the running and recently finished jobs. |
| `cancel_job` | Stop a job between events; held notes are released, a tape recording is stopped. |

</details>

## Guides the model reads

`get_guide(topic)` serves text from [`src/op_bridge/knowledge.py`](../src/op_bridge/knowledge.py)
and the modules it imports:

| Topic | Contents |
|---|---|
| `quickstart` | A piece in five moves; the entry point named in the server instructions. |
| `overview` | The Field in one page, what MIDI can and cannot do, with items verified on the device marked `*`. |
| `score` | The score JSON format. |
| `drums` | Drum grid notation and the drum workflow. |
| `arrangement` | The arrangement graph format and workflow. |
| `sounds` | What is known about each sound, the soundcheck, and how to choose. |
| `effects` | The ten effects: what each does, its knobs, what it is good for. LFOs and where their amount is at rest. The mixer and the master bus: what each control does, where it is heard, and what is not measured. |
| `sampler` | Both samplers, the resampling loop, units and open questions. |
| `sequencers` | Composing with the seven sequencers: who does what, recipes, what comes back as notes. |
| `tape` | Onto the tape, step by step: a part (`record_to_tape`), audio from the Mac (`stream_to_tape`) and words through the vocoder (`speak_through_vocoder`), with what their replies mean and what was measured. |
| `listening` | What tells how the Field sounds, the surest first, and what a listening model's words are worth. |
| `device` | [`docs/device.md`](device.md), the device brief with what was verified on the real Field (a copy ships inside the package, so an installed wheel serves it too). Without `section` it returns the contents, with `section=n` that section. |
| `manual`, `midi` | TE's user guide (contents first, then `section=page`) and MIDI tables, if you added local copies ([docs/reference](reference/README.md)). |
