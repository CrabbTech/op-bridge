<p align="center">
  <img src="docs/assets/banner.svg" width="100%" alt="op-bridge: lets an AI model play a hardware synthesizer over USB MIDI, and listen to what it played.">
</p>

<p align="center">
  <b>An MCP server that lets an AI model play a Teenage Engineering OP-1 field synthesizer,<br>
  record every take from the device's own audio, and check what was actually heard.</b>
</p>

<p align="center">
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white">
  <img alt="MCP server" src="https://img.shields.io/badge/MCP-server-1f2328">
  <img alt="macOS" src="https://img.shields.io/badge/platform-macOS-555555?logo=apple&logoColor=white">
  <a href="LICENSE"><img alt="MIT licence" src="https://img.shields.io/badge/license-MIT-2b7a3d"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/tools.md">All 61 tools</a> ·
  <a href="#making-a-finicky-device-reliable-and-honest">Engineering notes</a> ·
  <a href="docs/device.md">What was verified on the device</a>
</p>

op-bridge connects any MCP client (Claude Desktop, Claude Code, Codex, or claude.ai and ChatGPT
through a tunnel) to an OP-1 field plugged into a Mac. The model picks and designs sounds, plays
scores with velocity, automation and pitch bend, runs the tape and mixer, writes presets, and
programs drums and sequencers. The Field is the instrument and the studio; the computer only sends
MIDI and listens.

The listening is the point. Every take is recorded from the Field's USB audio and measured, so the
model works from what came out of the device, not from what it meant to send.

## What happens when you ask it to play something

1. **It orients itself.** The server's instructions send the model to `get_guide("quickstart")` and
   `get_status`: is the Field connected, its firmware and tempo, which mode the human has set, what the
   bridge last set on the device (the Field tells little else), and whether a job is already running.
2. **It chooses the sounds for this song.** You load other sounds between two songs, so `soundcheck` reads off the Field
   what all sixteen slots hold now, with every knob you have turned. A sound nobody has listened to plays a 20-second
   test: the Mac measures whether it plays chords, how fast it speaks, how long it rings and where on the keyboard it is
   good, and Gemini, once you have saved a Google key, says what it resembles and what it suits. What you say about a
   sound outranks both. When the slots do not hold what the song needs, the model picks from the library and loads it, or
   makes a new sound; what was in the slot is kept.
3. **It writes a score and checks it.** `validate_score` checks the notes against the Field's
   voices and range, against the sound they are for and, in guided mode, the session's key, tempo and parameter limits, before
   anything plays.
4. **It plays and records.** `play(score, record=true)` sets the Field's tempo to the score's, sends
   notes, CC automation, pitch bend and MIDI clock, and records the USB audio at the same time. Anything
   longer than about 25 seconds returns a `job_id` at once; the model polls `job_status` for the
   same result a direct call would give.
5. **It reads what was heard.** A real rehearsal take from 2026-09-30, trimmed (values from the
   take's JSON sidecar):

   ```jsonc
   {
     "take_id": "reh-voices-37-40-20260930-201215",
     "analysis": {
       "live_usb_channels": [3, 4],                       // the selected tape track's pair
       "main_mix": {"peak_db": -9.1, "rms_db": -26.4, "clipping_fraction": 0.0},
       "peak_db": -14.2, "rms_db": -31.0, "clipping_fraction": 0.0,
       "spectral_centroid_hz": {"median": 3996, "min": 1686, "max": 5192},
       "notes_checked": 16, "notes_heard": 16,
       "notes": [
         {"beat": 0.0, "pitch": "F#4", "heard": true, "prominence_db": 43.9, "onset_offset_ms": -4.5}
         // ... 15 more
       ]
     },
     "spectrogram": "view_spectrogram(\"reh-voices-37-40-20260930-201215\")"
   }
   ```

   Then it looks: `view_spectrogram` returns the image below, and `measure_take` adds band levels,
   a pitch track, harmonics and periodic movement when a question needs them.
6. **It asks for hands when it needs them.** Selecting a tape track is something MIDI cannot do, so
   the model calls `human_steps("select_track")` and relays the exact key presses, or, in a client that shows
   forms, `record_to_tape` asks the human itself. Then the bridge winds the tape, starts the recording, plays the part in
   time with the tape and checks that it is there. `backup_tape` keeps the stems on the Mac.

<table>
  <tr>
    <td width="50%"><img src="docs/assets/spectrogram-voices.png" alt="Spectrogram of a four-bar rehearsal of the voices part: horizontal harmonic lines changing with each chord, with two upward pitch bends."></td>
    <td width="50%"><img src="docs/assets/spectrogram-drums.png" alt="Spectrogram of a four-bar drum rehearsal: dense vertical strokes for each hit, busier in the second half."></td>
  </tr>
  <tr>
    <td><sub><b>Voices</b>, the take above. The pitch-bend rises written into the score show near 2 s and 8 s.</sub></td>
    <td><sub><b>Drums</b>, four bars at 80 BPM. Each hit is a vertical stroke.</sub></td>
  </tr>
</table>

<sub>Both images are exactly what the model receives from <code>view_spectrogram</code>, rendered by op-bridge from takes
recorded off the Field's USB audio on 2026-09-30. Time runs left to right, 0 to 8 kHz bottom to top; the red mark is the score start.</sub>

## How it works

```mermaid
flowchart LR
    model["AI model<br/>in any MCP client"]
    bridge["op-bridge<br/>MCP server"]
    field["OP-1 field"]
    take["take on disk<br/>WAV + JSON + spectrogram"]
    human(["human at the device"])

    model -->|"tool call, e.g. play(score)"| bridge
    bridge -->|"USB MIDI: notes, CC, clock"| field
    field -->|"USB audio: 8 or 10 channels"| bridge
    bridge -->|"record and analyse"| take
    take -->|"notes heard, levels, timing, image"| model
    bridge -.->|"human_steps: exact key presses"| human
    human -.->|"tape track, sequencers"| field
```

The server is one Python process ([`src/op_bridge/server.py`](src/op_bridge/server.py)) speaking
MCP over stdio, or Streamable HTTP for remote connectors. One lock guards the device, so two tool
calls never drive it at once.

## What it can do

| Area | What the model gets |
|---|---|
| **Sounds** | A library of every sound the bridge has met, any of them in any slot in about ten seconds, with nobody at the device. It reads what each slot holds, every knob as it stands, and listens to each new sound once; what you say about a sound stays with it. |
| **New sounds** | Shape one and keep it, let the Field roll the dice while Gemini listens for what you asked for, choose any engine, effect and LFO, or turn a recorded take into an instrument. |
| **Playing** | Scores with velocity, swing, humanize, CC automation, pitch bend and sustain, sent with MIDI clock. |
| **Drums** | A step-grid notation (accents, ghosts, ratchets, swing, sections), kit maps of all 24 keys that follow a kit from slot to slot. |
| **Sequencers** | Play chords into the Field's own arpeggio, tombola or stored steps and catch every note they make, as a score to edit and play on any sound. |
| **Tape and mix** | Transport, loops, per-track level, pan and mute, master EQ, effects and drive; stem backups. A song mixed on the Mac goes onto the four tracks as stereo stems. |
| **Arrangement** | A graph of sections and parts compiled to one score per track, recorded track by track. |
| **Listening** | Measurements of every take and every mix, spectrograms, and, when you ask for it, a model that hears ([listening.md](docs/listening.md)). |
| **Voices** | Speech through the Field's vocoder or onto tape through the USB input, scored for intelligibility. Optional; nothing assumes a vocal. |
| **Seeds** | Listen while the human plays and build on their chords, key and tempo. |

The full surface, 61 tools in ten groups, is in [docs/tools.md](docs/tools.md).

## Making a finicky device reliable and honest

The OP-1 field was not built to be driven by software. It reports little of its state, ignores notes on
the wrong channel, silently turns a malformed preset into a sample, and needs a human for several
steps. These are the decisions that make the integration dependable, with the file that shows each.

| Problem | What op-bridge does | Where |
|---|---|---|
| Documentation and reality disagree | Behaviour is tested on a real Field and written down with dates; untested items stay marked **verify**. The model's overview guide marks verified items with `*`. TE's reset CC did nothing in five trials on firmware 1.7.3 and restores a sound to the last knob on 1.7.6, so `revert_sound` asks the Field for its firmware first. | [`docs/device.md`](docs/device.md), [`knowledge.py`](src/op_bridge/knowledge.py) |
| The Field tells little | `get_status` asks it for its firmware and reads its tempo off the clock it sends; which sound each slot holds, and where its knobs stand, is read from its files at every soundcheck. For the rest it reports what the bridge last set, with a note saying hand changes are unknown. `set_device_state` takes the human's changes; `detect_mode` guesses synth or drum by ear and labels the result a guess. | [`device.py`](src/op_bridge/device.py), [`session.py`](src/op_bridge/session.py), [`server.py`](src/op_bridge/server.py) |
| Some steps need hands on the device | `human_steps` returns exact key presses for over 30 tasks (select a track, sampling, sequencer setup). Loading, saving and reading sounds needs none. Tools that hit such a step return the instruction in their result instead of failing. In a client with MCP elicitation (forms), the tools that record to tape and `set_master_effect` put the step to the human themselves and stop if they decline. | [`server.py`](src/op_bridge/server.py) |
| Chat clients cut a tool call off near a minute | Work expected to exceed 25 s runs as a background job; `job_status` returns the identical result, `cancel_job` stops it between events and releases held notes. A direct call that cannot get the device within 3 s fails at once, naming the job that holds it. | [`jobs.py`](src/op_bridge/jobs.py), [`server.py`](src/op_bridge/server.py) |
| A bad preset file becomes a sample on the device | How far each encoder goes was measured on a real Field, and presets are made within that. What a slot held goes into the library before anything is written to it, and every slot is read back afterwards. | [`library.py`](src/op_bridge/library.py), [`presets.py`](src/op_bridge/presets.py), [device.md §22](docs/device.md#22-the-file-mode-mtp-2026-12-22-firmware-176) |
| The Field's software runs out of memory when files are copied one after another | Its files are read in small pieces, a few at a time, and only sounds: what it stalled and crashed on is written down and not done again. A stalled transfer is cancelled properly, and when the Field stays away the reply says what to do. | [`mtp.py`](src/op_bridge/mtp.py), [device.md §22](docs/device.md#22-the-file-mode-mtp-2026-12-22-firmware-176) |
| Cables come out, chats are closed in the middle of a take, and macOS has its moods | Everything the bridge waits for has a limit. When the server ends, a call is cancelled or somebody calls `panic`, the notes and the tape are stopped first; a take ends about two seconds after the cable comes out, nothing of it is kept, and what it left sounding is ended when the cable is back. Each case was reproduced before it was fixed. | [`tests/test_server_end.py`](tests/test_server_end.py), [`tests/test_breakdowns.py`](tests/test_breakdowns.py), [device.md §23](docs/device.md#23-what-macos-does-to-a-program-that-plays-the-field-2026-12-22-macos-26) |
| A model's opinion is not a measurement | Analysis numbers come from the audio; drum takes are judged by onsets, not pitch. A listening model's words stand apart from what was measured, are shown in the table of sounds only after the model has passed a test on your own sounds, and never replace what you said. | [`player.py`](src/op_bridge/player.py), [listening.md](docs/listening.md) |
| The human stays in charge | Guided mode enforces key, tempo, polyphony, allowed slots and which parameter groups the model may touch. The model can only tighten constraints; the human loosens them from the CLI. Refusals come back as readable tool errors. | [`session.py`](src/op_bridge/session.py) (`Constraints.tighten`, `Config.check`) |
| Secrets and data leaving the machine | API keys are typed with hidden input into an owner-only file outside the repo. Audio goes to Google only when you have saved a Google key: the test notes of a soundcheck, once per sound (`hear=false` keeps them here), and what `backend="gemini"` is asked about. TE's manual is not redistributed; the tools that use it explain how to add your own copy. | [`scripts/set-secret.sh`](scripts/set-secret.sh), [`gemini.py`](src/op_bridge/gemini.py), [`docs/reference`](docs/reference/README.md) |
| Tests with and without the hardware | Device tests skip themselves when no Field is connected. With one they keep their takes out of your sessions, put the sound and the tempo back, and turn no knob unless you name a spare slot. The rest never touch it, including a test that drives the real MCP server over stdio the way a client does and one that drives it in-process through the SDK's client (schemas, cache hints, resources, forms). | [`tests/conftest.py`](tests/conftest.py), [`tests/test_mcp_surface.py`](tests/test_mcp_surface.py), [`tests/test_mcp_protocol.py`](tests/test_mcp_protocol.py) |

## Quick start

You need an OP-1 field on USB-C in normal mode, a Mac, Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/CrabbTech/op-bridge.git && cd op-bridge
uv sync
uv run op-bridge status        # shows whether the Field's MIDI port and audio device are visible
```

On the Field (hold shift + COM, then T1): set **midi** to channel 1 with clock, notes and other
on both, and **usb audio** to **10 channel**: then the main mix is captured, and the bridge can tell
whether the tape is running before it reads or loads sounds, which would stop it. On its tempo page
choose **beat match**. Grant microphone permission the first time macOS asks. Then add the server to
your client, for example Claude Code:

```bash
claude mcp add op-bridge -- uv --directory /ABSOLUTE/PATH/op-bridge run op-bridge serve
```

Claude Desktop, Codex CLI, and claude.ai or ChatGPT over a tunnel are in
[docs/setup.md](docs/setup.md). Ask for something ("play a slow four-bar progression on synth 3
and tell me what you heard"); the model takes it from there.

> [!NOTE]
> **Guided mode** keeps the model inside limits you set, for example `uv run op-bridge mode guided` and
> `uv run op-bridge constraints set key="D minor" tempo=96 allow_master=false` ([details](docs/setup.md#modes-and-constraints)).

## Files

Everything the bridge records is stored under `~/Music/op-bridge` (or `OP_BRIDGE_HOME`):
sessions of takes, seeds, samples and backups, and `library/`, which holds every sound as a preset file
that the Field reads. Put preset files of your own there, and the bridge can load them. The full layout is in [docs/setup.md](docs/setup.md#files).

## Tests

```bash
uv run pytest -q
```

All tests are functional: they run the tools on files in a temporary `OP_BRIDGE_HOME`, on a software Field
([`tests/virtual_field.py`](tests/virtual_field.py)) that answers MIDI with sound, and on the real one where it is attached.
Without it the tests that need it skip themselves. With it, `uv run pytest -m field` runs only those: they play for about
four minutes and leave the Field as it was. Those that turn knobs or load sounds run only when `OP_BRIDGE_SPARE_SLOT` names a synth slot they
may use, and put its sound back, with every knob as it stood; one records on the tape and waits for `OP_BRIDGE_SPARE_TAPE=1`.

<details>
<summary><b>Repository map</b></summary>

| Path | Contents |
|---|---|
| [`src/op_bridge/server.py`](src/op_bridge/server.py) | The MCP server: every tool, the job runner, the device lock. |
| [`src/op_bridge/signin.py`](src/op_bridge/signin.py) | Sign-in for a server reached through a tunnel (`--oauth`): the one-time code page and the tokens. |
| [`src/op_bridge/knowledge.py`](src/op_bridge/knowledge.py) | The guides the model reads through `get_guide`. |
| [`src/op_bridge/device.py`](src/op_bridge/device.py), [`player.py`](src/op_bridge/player.py) | USB MIDI and audio, score playback and take analysis. |
| [`src/op_bridge/mtp.py`](src/op_bridge/mtp.py), [`library.py`](src/op_bridge/library.py) | The Field's files over USB, and the library of sounds with what is known about each. |
| [`src/op_bridge/soundcheck.py`](src/op_bridge/soundcheck.py), [`hearing.py`](src/op_bridge/hearing.py), [`gemini.py`](src/op_bridge/gemini.py) | What a new sound is played and measured with, and what a listening model is asked about it. |
| [`src/op_bridge/analysis.py`](src/op_bridge/analysis.py) | Levels, pitch, harmonics, onsets, modulation, spectrograms, STOI. |
| [`src/op_bridge/presets.py`](src/op_bridge/presets.py), [`authoring.py`](src/op_bridge/authoring.py), [`sampler.py`](src/op_bridge/sampler.py) | Preset files: reading them, checking them, and making new ones. |
| [`src/op_bridge/drums.py`](src/op_bridge/drums.py), [`kits.py`](src/op_bridge/kits.py) | Drum grid notation and kit maps. |
| [`src/op_bridge/jobs.py`](src/op_bridge/jobs.py) | Background jobs. |
| [`src/op_bridge/session.py`](src/op_bridge/session.py) | Config, modes, constraints, sessions, device state, secrets loading. |
| [`adapters/qwen_audio/`](adapters/qwen_audio) | Optional local audio-model installer and adapter. |
| [`scripts/`](scripts) | Secret storage, Claude Desktop registration, manual extraction, an effect-knob sweep, the test a listening model has to pass. |
| [`examples/lofi_vocoder_song.py`](examples/lofi_vocoder_song.py) | The script behind the first piece recorded to tape. |

</details>

## Documentation

- [docs/setup.md](docs/setup.md): install, Field settings, every client, modes, CLI, secrets, files.
- [docs/tools.md](docs/tools.md): capabilities and all 61 tools, grouped.
- [docs/listening.md](docs/listening.md): measurements, the soundcheck, spectrograms, and what a listening model's words are worth.
- [docs/device.md](docs/device.md): the device brief and what was measured on a real Field (served to the model as `get_guide("device")`).
- [docs/reference/](docs/reference/README.md): how to add your own copy of Teenage Engineering's user guide and MIDI tables; they are not distributed here.

## About

Built by Tyler Crabb, working with AI coding agents (Claude Code and Codex), and exercised against a
real OP-1 field; [docs/device.md](docs/device.md) records what was verified on the device.

op-bridge is an independent project, not affiliated with or endorsed by Teenage Engineering.
OP-1 is a trademark of Teenage Engineering.

Released under the [MIT licence](LICENSE).
