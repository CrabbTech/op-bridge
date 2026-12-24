# Setup

- [Requirements](#requirements)
- [Install](#install)
- [Settings on the Field](#settings-on-the-field)
- [Connect a client](#connect-a-client): [Claude Desktop](#claude-desktop) ·
  [Claude Code](#claude-code) · [Codex CLI](#codex-cli) · [claude.ai and ChatGPT](#claudeai-and-chatgpt-remote-connector)
- [Modes and constraints](#modes-and-constraints)
- [Command line](#command-line)
- [Secrets](#secrets)
- [Files](#files)
- [Environment variables](#environment-variables)

## Requirements

- An OP-1 field connected over USB-C, in normal mode.
- macOS. The bridge reaches the Field's files through Apple's IOKit, and the speech tools use the Mac's
  built-in `say`; the project has only been run on a Mac. Loading and reading sounds takes firmware 1.7.3 or newer.
- Python 3.11 or newer and [`uv`](https://docs.astral.sh/uv/).

## Install

```bash
git clone https://github.com/CrabbTech/op-bridge.git && cd op-bridge
uv sync
uv run op-bridge status
```

`status` prints the configuration and whether the Field's MIDI port and audio device are visible.

The first audio capture on macOS asks for microphone permission for the process that runs the
server; grant it. (On the device, the very first capture stalled until the prompt was answered:
[device.md §9](device.md#9-verified-on-the-device-2026-09-26).)

## Settings on the Field

On the Field (hold shift + COM, then T1 for system settings):

- **midi**: channel 1 (or tell the bridge with `uv run op-bridge channel N`), clock **out** or
  **both**, notes **both**, other **both**. The Field ignores notes on any other channel, and sends its
  sequencers' notes back only with notes set to out or both.
- **system > usb audio**: **10 channel** (labelled 10CH; main stereo plus tape tracks 1-4) so the
  main mix is captured as well as the tracks. In 8-channel mode `get_status`
  says so in `notes_for_human`. In stereo the bridge cannot see which tape track is selected, nor whether it is free
  where a part goes: it records all the same, and says so. Nor can it see whether the tape is running, which reading the
  Field's files would stop, so `soundcheck`, `load_sounds`, `keep_sound` and `sound_search` need 8 or 10 channels.
- **tempo** (the metronome key, ochre encoder): sync mode **beat match**. The Field then keeps the time: its tape always
  runs at its own speed, and the bridge reads the tempo off its clock. In midi sync the tape follows the bridge's clock,
  and a take is recorded at the wrong speed when the two tempos differ.
- Keep the Field in normal mode. To read or load sounds the bridge opens its file mode itself for some seconds, in
  which the Field shows its connect screen and is silent (see [device.md](device.md)). Close Field Kit first.

The model can ask for any of these with `human_steps("midi_settings")` or
`human_steps("usb_audio_mode")`, which return the exact key presses.

## Connect a client

Every client sees the same 64 tools and the same guides (a client that can show forms, MCP
elicitation, is also asked for the hand steps directly); the server carries its own instructions
(`get_guide("quickstart")`, then `get_status`), so a new session needs no preamble beyond what you
want made.

### Claude Desktop

`claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "op-bridge": {
      "command": "uv",
      "args": ["--directory", "/ABSOLUTE/PATH/op-bridge", "run", "op-bridge", "serve"]
    }
  }
}
```

On macOS the desktop app keeps this file in memory and writes its copy back on quit, so an entry
added while the app is running is lost. Either edit with the app closed, or run this from any
terminal (a detached worker quits Claude, merges the entry with a backup, and relaunches it):

```bash
python3 scripts/register-claude-desktop.py              # quit Claude, write, relaunch
python3 scripts/register-claude-desktop.py --no-restart # only write; refuses while Claude runs
```

The script writes `/opt/homebrew/bin/uv` as the command (Homebrew's location on Apple Silicon);
edit the entry if `uv` lives elsewhere. It logs to `~/Music/op-bridge/register-claude-desktop.log`.

### Claude Code

```bash
claude mcp add op-bridge -- uv --directory /ABSOLUTE/PATH/op-bridge run op-bridge serve
```

### Codex CLI

`~/.codex/config.toml`:

```toml
[mcp_servers.op-bridge]
command = "uv"
args = ["--directory", "/ABSOLUTE/PATH/op-bridge", "run", "op-bridge", "serve"]
```

(or `codex mcp add op-bridge -- uv --directory /ABSOLUTE/PATH/op-bridge run op-bridge serve` on
versions that have `codex mcp`). Any other stdio MCP client takes the same command and arguments.

### claude.ai and ChatGPT (remote connector)

Both need a public HTTPS URL. Start a tunnel, then run the server over Streamable HTTP with a secret
path and the address the tunnel printed:

```bash
cloudflared tunnel --url http://localhost:8765
```

```bash
uv run op-bridge serve --http --port 8765 --path-secret auto --public-url https://YOUR-TUNNEL-HOST
```

The server prints its local URL, for example `http://127.0.0.1:8765/<secret>/mcp`, and the connector
URL, which is the tunnel's address plus the same path. In claude.ai: Settings > Connectors > Add custom
connector, paste the URL, no OAuth. In ChatGPT: Settings > Connectors > Advanced > Developer mode,
add the URL.

The secret path is the only access control, so treat the URL like a password and restart with a
new one when done. Anyone with the URL can play your Field, change the sounds on it and read the
session files, nothing more on the Mac. (With a Gemini key saved, they can also have Gemini listen,
at your cost.) Over HTTP the tools that take a file path (`author_sampler_preset`,
`sample_from_take`, `listen_to_take`, `stream_to_tape`, `speech_intelligibility`) read only files
under `~/Music/op-bridge` (`OP_BRIDGE_HOME`), that is the sessions' takes, seeds, samples and
backups, where over stdio they read any WAV on the Mac. `--no-confine-paths` lifts that over HTTP
and `--confine-paths` applies it to a stdio server; `get_status` reports which applies as
`file_access`.

`--public-url` keeps the MCP SDK's Host and Origin checks on behind the tunnel. The server answers
only requests whose Host header is the tunnel's host or this computer's own (`127.0.0.1`,
`localhost`, `::1`); any other gets 421. A request without an Origin header, which is what a client
that is no web page sends, passes on its Host alone. One that names an Origin must come from the
tunnel's address, `https://claude.ai`, `https://claude.com`, `https://chatgpt.com` or this computer;
any other gets 403, and the server prints the refused Origin with the flag that lets it in,
`--allow-origin https://that-origin` (may be given more than once). A quick tunnel gets a new host
each time it starts, so start the server again with the new address.

`--public`, instead of `--public-url`, makes the server accept any Host and Origin header (it turns
off the SDK's DNS-rebinding protection). It is the fallback for a tunnel whose address is not known
when the server starts; leave both off for local use. A `--host` other than this computer's own,
without `--public-url`, is not checked either: give `--public-url http://THAT-ADDRESS:8765` to have it
checked.
A server that others can reach, with `--public-url`, `--public` or a `--host` other than `127.0.0.1`,
`localhost` or `::1`, is refused without `--path-secret` (or `--oauth`, below), and with a secret
typed by hand that is shorter than 16 characters, so the Field is never exposed without a secret in
the URL that nobody could guess, or a sign-in. With a secret in the URL the server logs no line for
each request, so the secret does not end up in a log. Stop the tunnel when you are done.

#### Sign-in instead of a secret in the URL (`--oauth`)

A URL that is its own password ends up in browser histories and in other people's logs. With
`--oauth` the URL holds no secret: a client has to sign in, and the sign-in is a one-time code that
only this terminal shows.

```bash
cloudflared tunnel --url http://localhost:8765
```

```bash
uv run op-bridge serve --http --port 8765 --oauth --public-url https://YOUR-TUNNEL-HOST
```

1. The server prints the connector URL, `https://YOUR-TUNNEL-HOST/mcp`. In claude.ai: Settings >
   Connectors > Add custom connector, paste it, and leave the OAuth client fields empty.
2. Connect. The browser opens a page of the bridge, "Sign in to the OP-1 field bridge", which names
   the app that asks and the site the browser goes back to (`claude.ai`).
3. The terminal shows a line like `sign-in request 1: code K7QM-3XPD ...`. Type that code into the
   page. The browser returns to Claude, and the connector is connected.

From then on the client sends a token in a header with every request. What to know:

- **The address is fixed when the server starts**, because clients are told where to sign in. A
  quick tunnel keeps its host for as long as it runs; start it first and the server second, and
  after a new tunnel add the connector again under the new address. A tunnel with a name of its own
  (a named cloudflared tunnel on your domain, or the domain ngrok assigns your account) keeps the
  address for good. `--oauth` needs an `https` address, and it takes the place of `--path-secret`.
- **Sign-ins live in memory.** Stopping the server signs every client out; after a restart Claude
  asks you to connect again, and you type a new code. Nothing is written to disk.
- **The code** is good for one request, five minutes and five tries. Ten wrong codes within ten
  minutes pause every new sign-in until they are ten minutes old; clients that are signed in go on
  working. A code that appears when you are not connecting is someone else's request: ignore it,
  it expires.
- **Where a sign-in may be sent back to**: Claude's callback (`https://claude.ai/api/mcp/auth_callback`),
  a program on the computer of the browser (`http://localhost:...`, which is how Claude Code
  connects), and nothing else. A client with another callback, such as ChatGPT, is refused when it
  registers, and the terminal prints the address: start the server again with
  `--oauth-redirect THAT-ADDRESS` if the client is yours.
- **Tokens**: an access token lasts an hour and is bound to this server's address; the client renews
  it by itself with a refresh token that is replaced at every use and lasts 30 days from its last
  use. A replaced refresh token that comes back later ends that sign-in.
- **The log**: the server prints a line for each request with its method, path and status, never the
  query or a header, so neither a code nor a token is written anywhere but the one line that shows
  you the one-time code. The server keeps only hashes of codes and tokens.

Signed in, a client can do what a holder of the secret URL can: play the Field, change its sounds
and read the session files (the paragraph on file paths above applies). The path secret stays the
simple option for a quick session; they cannot be combined.

## Modes and constraints

Two modes:

- **freeform**: every tool is available.
- **guided**: the human owns the settings and sets constraints, which the tools enforce: key
  (the notes of scores, arrangements, chords and endless melodies must belong to it), tempo or tempo
  range, maximum polyphony, maximum take length, allowed slots, and which groups the model may touch
  (sound select, sound design, master, mixer, transport, tempo change, CC parameters in scores), plus
  free-text notes. Drums are in no key, so the key leaves out drum patterns and what is played on a kit
  that the bridge loaded itself; that the model says the Field is in drum mode is not enough. Auditions,
  soundchecks and sound searches play their own test notes, which the key and the polyphony limit do not apply to.

The model can only tighten constraints (`set_constraints`); the human loosens them from the CLI:

```bash
uv run op-bridge mode guided
uv run op-bridge constraints set key="D minor" tempo=96 allow_master=false allowed_slots="synth 1,synth 3,drum 2"
uv run op-bridge constraints show
uv run op-bridge constraints clear
uv run op-bridge mode freeform
```

A refused call comes back to the model as a readable tool error naming the constraint, for example
`PermissionError: guided mode: master is reserved for the human (constraint allow_master=false)`.

If the settings file cannot be read, or holds a value no setting takes, the bridge sends nothing to the
Field, because falling back to the defaults would lift your limits; only `panic` still works. Correct the
file, or run `uv run op-bridge mode guided` (or `freeform`): it names what was wrong, starts without it, and
keeps the damaged file beside the new one. `uv run op-bridge constraints clear` repairs it as well and keeps
the mode the file names; where that is lost, the mode is guided.

## Command line

| Command | What it does |
|---|---|
| `op-bridge serve [--http --host --port --path-secret --public-url --allow-origin --public --oauth --oauth-redirect --confine-paths]` | Run the MCP server (stdio by default; `--confine-paths` is on with `--http`). |
| `op-bridge status` | Configuration and whether the Field is visible. |
| `op-bridge mode freeform\|guided` | Set the mode. |
| `op-bridge constraints set\|clear\|show [key=value ...]` | Human-side constraints. |
| `op-bridge channel N` | Tell the bridge which MIDI channel the Field is set to. |
| `op-bridge probe` | Characterize the connected Field. |
| `op-bridge sessions` / `op-bridge use NAME` | List sessions; switch session. |

Run them with `uv run` from the checkout.

## Secrets

Keys never live in the repository. They go in `~/Music/op-bridge/secrets.env`, an owner-only file:

```bash
bash scripts/set-secret.sh GEMINI_API_KEY     # optional: Gemini describes every new sound once, picks among random ones, and judges a mix when asked to
```

[`scripts/set-secret.sh`](../scripts/set-secret.sh) reads the value with hidden input, so it never
appears in a chat or in shell history, and writes the file with mode 600 in a directory with mode
700 (the script always writes to `~/Music/op-bridge`, even when `OP_BRIDGE_HOME` points
elsewhere). Type only the name after it and the key when it asks: it takes no other name than the one the bridge reads, so a key in
the wrong place is refused. The bridge reads a key from this file at the moment it uses it, and from nowhere else, so a new key
needs no restart, and no other program the bridge starts gets to see it. `.gitignore` also excludes `secrets.env` and `*.env`.

The key is not required. Without it, random sounds are picked by rules from what was measured, and listening uses the
local model (or nothing, if it is not installed).

## Files

Everything the bridge records lives under `~/Music/op-bridge` (override with `OP_BRIDGE_HOME`):

| Path | Contents |
|---|---|
| `config.json` | Mode, constraints, MIDI channel, latency, current session. |
| `device-state.json` | What the bridge last set on the Field (mode, slots, tempo, master effect), with timestamps. |
| `sessions/<name>/takes/` | Every take and audition: `<id>.wav`, `<id>.json` (score and analysis), `<id>.png` (spectrogram). |
| `sessions/<name>/seeds/` | Captured seeds. |
| `sessions/<name>/samples/` | Cuts made by `sample_from_take` (listed by `get_status`). |
| `sessions/<name>/backups/` | Tape stem backups from `backup_tape`. |
| `sessions/<name>/speech/` | Speech rendered on the Mac for the vocoder and for `stream_to_tape`. |
| `sessions/<name>/kits/` | What each key of a drum slot sounded like when `soundcheck` played it. |
| `sessions/<name>/reviews/` | Audio-model reviews and the exact excerpts they heard. |
| `kits/` | The saved kit map of each drum slot, your labels included. |
| `library/synth/`, `library/drum/` | Every sound the bridge can load, one preset file each, named as it is called. Files you put here are sounds too; rename or delete them as you like. |
| `library/cards.json`, `library/checks/` | What is known of each sound: your words, what a soundcheck measured, what Gemini heard, and the recordings of the soundchecks. |
| `library/removed/` | Sounds that `remove_sound` took out, and older ones that were set aside when their slot got another sound (the last eight of those stay in the library). |
| `field-backup/`, `sounds/`, `staging/`, `engine-catalog.json` | From versions before December 2026; nothing reads them any more. |
| `.lock` | Held for a moment by whichever server writes one of these files, because every client starts one of its own. |
| `reference/` | Your copies of TE's manual and MIDI tables, for an installation without a checkout ([docs/reference](reference/README.md)). |
| `secrets.env` | Optional API keys (above). |

## Environment variables

| Variable | Default | Effect |
|---|---|---|
| `OP_BRIDGE_HOME` | `~/Music/op-bridge` | Where config, sessions and backups live. Tests point it at a temp dir. |
| `OP_BRIDGE_SYNC_LIMIT` | `25` | Seconds a tool call may take before the work becomes a background job. |
| `OP_BRIDGE_LISTENER_HOME` | `$OP_BRIDGE_HOME/listener` | Where the optional local audio model is installed. |
