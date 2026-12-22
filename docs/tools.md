# Tools and capabilities

op-bridge exposes **64 MCP tools**, four resource templates (`opbridge://guide/{topic}`, the same
text as `get_guide`, and `opbridge://takes/{id}.json`, `.png` and `.wav`: a take's record, spectrogram
and audio) and one prompt (`make_a_track`). Every client sees the same surface. The server carries
its own instructions, so a new session needs no preamble: the model starts with
`get_guide("quickstart")` and `get_status`.

The schemas carry the limits (slot 1-8, kind `synth` or `drum`, the score format with every field
described, the tape actions, the effect names), so a wrong value is refused with the allowed ones
before anything reaches the device, and so is an argument or a score field that does not exist (a tool that takes no
arguments ignores what it is given). The tool list never changes while the server runs and says so
with an hour-long cache hint; resource reads carry a five-minute private one.

The authoritative descriptions are the docstrings in [`src/op_bridge/server.py`](../src/op_bridge/server.py);
this page summarises them.

- [What the model can do](#what-the-model-can-do)
- [Tool reference](#tool-reference)
- [Guides the model reads](#guides-the-model-reads)

## What the model can do

- **Shaping sounds**: load any of the 16 slots, turn every encoder on the engine, envelope, FX and LFO
  pages, randomize or revert a patch, and *author presets* (engine type, FX type, LFO type, octave,
  envelope, and the play mode, portamento, bend range and volume that MIDI cannot reach; no play mode
  has been heard on the device yet) from Field-written values, installed when the Field is in disk mode. The Field validates preset values
  per engine, so an authored file starts from a preset the Field wrote and stays within the values
  `learn_engines` has collected; an encoder known at one value only is shaped live over CC instead.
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
  synth sampler preset (`author_sampler_preset`, 6 s, positions on the Field's fixed 6 s timeline)
  installed in the same disk-mode round: play a sound, record it, cut it, author it.
  Sampling from the Field's inputs stays a human action with exact key presses in `human_steps`.
- **Sequencers**: the human switches one on and fills it; `run_sequencer` plays chords or keys into it, or
  only listens to one that runs by itself, and catches every note it makes, because the Field sends them back.
  `score_from_take` turns a caught run, or what the human played in a seed, into a score to cut, straighten,
  transpose and play on any sound. Sketch alone gives sound but no notes. No MIDI message stores notes in a
  sequencer. `list_sequencers` and `get_guide("sequencers")` say what each did on the real Field.
- **Drums**: a grid notation the model writes from any step diagram (accents, ghosts, ratchets, swing,
  chained sections), kit maps that label all 24 keys of a kit from their audio with human corrections and
  follow the kit when the human picks it for another slot, and beats played on the Field or recorded to tape.
- **Sounds**: every sound has a card, kept with the sound and not with its slot: what you said about it, what a
  soundcheck measured, what Gemini heard, and what its preset file says. A song starts with `soundcheck`: it goes through the slots,
  knows a sound it has met by one note, and plays the same 20 s test on each new one, which measures
  whether it plays chords, how fast it speaks, how long it rings, and where on the keyboard it is good and how bright
  it is there. `sounds` has it all in one table. A score is checked against the sound it is for, and the parts of
  an arrangement against each other. Words you once gave by slot wait beside the slot until you say whether they
  still fit. `sound_search` randomizes a slot and scores each roll against a request, by local rules or by TypeSafe's
  Jev when `TYPESAFE_API_KEY` is set in `~/Music/op-bridge/secrets.env` (owner-only file, read when it is used) and
  the judge mode allows it: `uv run op-bridge judge auto|local|jev`. Everything works without Jev.
- **Arrangement**: a node graph of sections, parts (a clip per section: score, drum pattern, chords,
  reuse, rest), automation and edges; compiled to one score per part and recorded track by track.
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
  meanwhile. `wait=false` forces a job, `wait=true` insists on waiting. The threshold is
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
| `get_status` | Connection state, the Field's firmware and, while it sends clock, its tempo, USB audio layout, mode and constraints, what the bridge last set, running jobs, session contents, staged presets, how much is known about the sounds, judge and listener status. Called first. |
| `get_guide` | Reference text by topic (see [below](#guides-the-model-reads)); the two long ones come as contents, then by section. |
| `search_manual` | Searches TE's user guide for a phrase, or for pages with all its words, with page numbers, if you added a local copy ([docs/reference](reference/README.md)); otherwise says how to add it. |
| `human_steps` | Exact key presses for what only the human can do: select a tape track, disk mode, USB audio mode, MIDI settings, sampling, sequencer setup, effect toggle, revert a preset, snapshots that teach the bridge an engine's range, and more. |
| `list_engines` | Synth engines, FX and LFOs with what each of the four encoders does, and what this Field's own files hold: the presets known per engine, the effect and LFO types. |
| `list_sessions` / `use_session` | List sessions on disk; switch to or create one. |
| `set_constraints` | Tighten the guided-mode constraints. Never loosens them. |
| `set_device_state` | Tell the bridge what the human changed by hand: mode, slot, master effect type, or the tempo when `get_status` could not read it. |
| `detect_mode` | Device. Guess synth vs drum mode by ear from two adjacent keys; reported as a guess with its evidence. |

</details>

<details>
<summary><b>Sounds and effects</b> (11)</summary>

| Tool | What it does |
|---|---|
| `sounds` | The table of all sixteen slots to choose from, or everything about one sound: what the human said, how to write for it, its measurements, effect and, for a kit, every key. |
| `soundcheck` | Device, job. The start of every song: audition what the slots hold now. A sound the bridge has met is known by one note, a kit by six keys; a new one gets the whole test of 20 s, or its 24 keys, and with a Google key saved Gemini describes it. `slots` names some, `again=true` repeats the whole test, `hear=false` sends nothing to Google. |
| `describe_sound` | Keep words about the sound in a slot; they go with the sound. `is_now` names the sound the human has loaded. |
| `select_sound` | Device. Load synth or drum slot 1-8 (program change). |
| `set_parameters` | Device. Turn encoders of the loaded sound by name (engine, envelope, FX, LFO), 0-127. `octave` is a step: below 64 one down, 64 or more one up. |
| `randomize_sound` | Device. CC 62, like shift + drop; `revert_sound` brings the saved preset back. |
| `revert_sound` | Device. Bring the loaded sound back to its saved preset, also after `randomize_sound` (CC 63, firmware 1.7.6). |
| `audition` | Device. Play a note, a chord or, on a kit, keys by role or name while recording; returns level, brightness, attack, release, latency, notes heard and a spectrogram id. |
| `sound_search` | Device, job. Randomize a slot repeatedly and score each roll against a request; the last roll is what stays loaded. |
| `set_effect` | Device. Turn the loaded patch's effect by knob name, or by position `"1"` to `"4"` when the type is unknown; the fazer also takes a rate in Hz. |
| `set_master_effect` | Device, asks. Turn the master effect by knob name; when the type is unknown it asks the human which effect the mixer's T3 page shows and remembers the answer. |

</details>

<details>
<summary><b>Presets, samples and the Field's disk</b> (9)</summary>

| Tool | What it does |
|---|---|
| `author_synth_preset` | Stage a synth preset that starts from one the Field wrote (`based_on`, or a factory preset of the engine): engine knobs, FX, LFO, octave, envelope and `voice` (play mode, portamento, bend range, volume), all within the values the Field's files show. What goes beyond them, or has not been heard yet (the play modes), is listed as unverified. |
| `author_sampler_preset` | Stage a synth sampler preset from any WAV of up to 6 s, with root note and region; FX, LFO, envelope and `voice` as above. |
| `sample_from_take` | Cut a faded, optionally normalised region of a take into the session's `samples/`. |
| `list_staged_presets` / `discard_staged` | See or drop presets waiting for disk mode. |
| `install_presets` | Disk mode, job, asks. Check every staged file against what the Field writes (nothing is copied if one fails, or if a slot is reserved for the human), back up the slots being replaced, copy each file and compare it byte for byte, eject, wait for the Field to return. |
| `restore_slot` | Stage an earlier sound of a slot for the next install: what the last install overwrote, or what was saved there since. It lists the slot's other sounds, and any of them can be named instead. |
| `learn_engines` | Collect every distinct set of values the Field has written, per engine, FX and LFO type, from the mounted disk and all backups; authoring stays within them. |
| `backup_disk` | Copy all of the Field's preset files to a dated backup folder. |

</details>

<details>
<summary><b>Playing and recording</b> (4)</summary>

| Tool | What it does |
|---|---|
| `validate_score` | Check a score's format, then the Field's limits and the session constraints, without playing it. |
| `play` | Device, job. Play a score on the loaded sound; with `record=true` capture, analyse and save the take. |
| `record_to_tape` | Device, job, asks. Record a part on the selected tape track from a given bar, in time with the tape, and check that it is there. |
| `panic` | Device. All notes off, pedal up and pitch bend centred on every channel. |

</details>

<details>
<summary><b>Takes and analysis</b> (7)</summary>

| Tool | What it does |
|---|---|
| `list_takes` / `get_take` | The session's takes, auditions included, with their audio length; the full record (score and analysis) of one. |
| `view_spectrogram` | The spectrogram image of a take, audition or seed; `log_frequency=true` draws it from 30 Hz. A sample cut, a backup stem or a main mix, named by its file stem, is drawn when asked for. |
| `hear_take` | An excerpt of a take's audio as an MCP audio block (16-bit WAV, 30 s at most) for clients and models that take audio input; the whole file is the resource `opbridge://takes/{id}.wav`. |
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
| `set_mixer` | Device. Tape track 1-4 volume, pan, mute. |
| `set_master` | Device. Master FX encoders, left, right, drive, release, EQ. Heard on a take's main mix, not on its own pair. |
| `backup_tape` | Device, job. Play the tape and record every USB channel, then split into stems. |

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
<summary><b>Sequencers, seeds and arrangement</b> (8)</summary>

| Tool | What it does |
|---|---|
| `list_sequencers` | The seven sequencers, how a hand fills each, and what it did when the bridge played into it. |
| `run_sequencer` | Device, job. Play chords into the sequencer that is switched on, or only listen to it, and catch the notes it makes as a score. |
| `score_from_take` | A score of the notes a sequencer made in a take or the human played in a seed: cut, put on a grid, transposed. |
| `capture_seed` | Device, job. Listen while the human plays: notes, chords, progression, key and tempo guesses, audio. |
| `list_seeds` / `get_seed` | Seeds in the session; everything captured for one. |
| `compile_arrangement` | Compile a node graph of sections, parts and automation into one score per part. |
| `play_arrangement_part` | Device, job, asks when `to_tape`. Play or record one part on its sound, moved by octaves into the range of that sound where it has to be. |

</details>

<details>
<summary><b>Voice and USB audio input</b> (4)</summary>

| Tool | What it does |
|---|---|
| `list_voices` | Voices the Mac's built-in speech engine offers (offline), all or those of one language. |
| `speak_through_vocoder` | Device, job, asks when `to_tape`. Stream synthesised speech into the Field's USB input while holding carrier chords; reports STOI and on-beat error. |
| `stream_to_tape` | Device, job, asks. Stream a WAV or spoken text into the Field's USB input, dry, and record it on the tape from a given bar; `start="play"` rehearses it against what is there. |
| `probe_usb_input` | Device. Send a test tone into the USB input and check it comes back. |

</details>

<details>
<summary><b>Background jobs</b> (3)</summary>

| Tool | What it does |
|---|---|
| `job_status` | Status, stage, elapsed and remaining seconds, and when done the result a direct call would have returned. |
| `list_jobs` | Running and recently finished jobs. |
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
| `effects` | The ten effects: what each does, its knobs, what it is good for. |
| `sampler` | Both samplers, the resampling loop, units and open questions. |
| `sequencers` | Composing with the seven sequencers: who does what, recipes, what comes back as notes. |
| `listening` | What tells how the Field sounds, the surest first, and what a listening model's words are worth. |
| `device` | [`docs/device.md`](device.md), the device brief with what was verified on the real Field (a copy ships inside the package, so an installed wheel serves it too). Without `section` it returns the contents, with `section=n` that section. |
| `manual`, `midi` | TE's user guide (contents first, then `section=page`) and MIDI tables, if you added local copies ([docs/reference](reference/README.md)). |
