"""Sound profiles, classification and ranking on real synthesized audio and real Field preset files."""
import os

import numpy as np
import pytest

from op_bridge import sounds as SO

BACKUP = os.path.expanduser("~/Music/op-bridge/field-backup/2026-09-26-disk/synth/user")
SR = 44100


def _note(freq, seconds, attack_s=0.005, decay_to=1.0, bright=1.0, noise=0.0):
    t = np.arange(int(seconds * SR)) / SR
    x = np.sin(2 * np.pi * freq * t) + bright * 0.5 * np.sin(2 * np.pi * 2 * freq * t) + bright * 0.25 * np.sin(2 * np.pi * 3 * freq * t)
    env = np.minimum(1.0, t / attack_s) * (decay_to + (1 - decay_to) * np.exp(-t * 4))
    x = 0.3 * x * env + noise * np.random.default_rng(1).normal(0, 0.3, len(t)) * env
    return x.astype(np.float32)


def _take(x, tail=1.0):
    pre = np.zeros(int(0.3 * SR), np.float32)
    post = np.zeros(int(tail * SR), np.float32)
    mono = np.concatenate([pre, x, post])
    return np.stack([mono, mono], axis=1), len(pre), len(pre) + len(x)


def test_sustained_dark_note_tags_as_bass_or_pad():
    audio, on, off = _take(_note(55.0, 1.2, bright=0.3))
    f = SO.measure(audio, SR, on, off, 33)
    tags = SO.tags_for(f)
    assert "sustained" in tags["tags"] and ("dark" in tags["tags"] or "sub-heavy" in tags["tags"])
    assert "bass" in tags["roles"]
    assert f.harmonicity_db > 8 and abs(f.pitch_error_cents or 0) < 20


def test_plucky_bright_note_tags_as_keys_or_pluck():
    audio, on, off = _take(_note(440.0, 1.2, attack_s=0.003, decay_to=0.05, bright=1.5))
    f = SO.measure(audio, SR, on, off, 69)
    tags = SO.tags_for(f)
    assert f.attack_ms is not None and f.attack_ms < 25 and f.sustain_ratio_db < -6
    assert "keys" in tags["roles"] or "pluck" in tags["roles"] or "percussive" in tags["roles"]


def test_noise_tags_as_fx():
    audio, on, off = _take(_note(200.0, 1.0, noise=1.0) * 0.2)
    f = SO.measure(audio, SR, on, off, 55)
    assert "noisy" in SO.tags_for(f)["tags"]


def test_local_ranking_prefers_matching_tags():
    cands = [{"id": "a", "tags": ["dark", "sustained", "harmonic"], "roles": ["bass", "pad"], "engine": "dsynth", "name": "back bass"},
             {"id": "b", "tags": ["very bright", "short", "harmonic"], "roles": ["pluck"], "engine": "cluster", "name": "sparkle"}]
    assert SO.local_rank(cands, "dark sustained bass")[0][1]["id"] == "a"


def _saw(freq, seconds):
    t = np.arange(int(seconds * SR)) / SR
    x = sum(np.sin(2 * np.pi * freq * h * t) / h for h in range(1, 13))
    return (0.2 * x).astype(np.float32)


def _square(freq, seconds):
    t = np.arange(int(seconds * SR)) / SR
    x = sum(np.sin(2 * np.pi * freq * h * t) / h for h in range(1, 13, 2))
    return (0.2 * x).astype(np.float32)


def test_hollow_versus_rich_and_pulsing_are_described():
    audio, on, off = _take(_square(220.0, 1.2))
    d = SO.describe(SO.measure_deep(audio, SR, on, off, 57))
    assert "hollow" in d, d
    audio, on, off = _take(_saw(220.0, 1.2))
    deep = SO.measure_deep(audio, SR, on, off, 57)
    assert deep["harmonics_above_minus40db"] >= 8 and "rich" in SO.describe(deep), deep
    t = np.arange(int(1.2 * SR)) / SR
    trem = (_saw(220.0, 1.2) * (0.6 + 0.4 * np.sin(2 * np.pi * 5.0 * t))).astype(np.float32)
    audio, on, off = _take(trem)
    deep = SO.measure_deep(audio, SR, on, off, 57)
    assert deep["level_mod_hz"] and 4.0 <= deep["level_mod_hz"] <= 6.0, deep
    assert any(s.startswith("pulsing") for s in SO.describe(deep))


def test_a_tone_that_stands_still_is_not_called_moving():
    t = np.arange(int(1.6 * SR)) / SR
    for midi in (28, 33, 41, 48, 55, 60, 72):
        f0 = 440.0 * 2 ** ((midi - 69) / 12)
        for name, x in (("sine", 0.3 * np.sin(2 * np.pi * f0 * t)), ("saw", _saw(f0, 1.6)), ("dying saw", _saw(f0, 1.6) * np.exp(-2.0 * t))):
            audio, on, off = _take(np.asarray(x, dtype=np.float32))
            deep = SO.measure_deep(audio, SR, on, off, midi)
            assert deep["level_mod_hz"] is None and deep["brightness_mod_hz"] is None and not any("Hz" in d for d in SO.describe(deep)), (midi, name, deep)
    dull = np.minimum(1.0, 0.55 + 0.45 * np.sin(2 * np.pi * 3.0 * t))          # the upper harmonics come and go three times a second
    wobble = 0.2 * np.sin(2 * np.pi * 130.81 * t) + dull * (_saw(130.81, 1.6) - 0.2 * np.sin(2 * np.pi * 130.81 * t))
    audio, on, off = _take(wobble.astype(np.float32))
    deep = SO.measure_deep(audio, SR, on, off, 48)
    assert 2.0 <= deep["brightness_mod_hz"] <= 4.0 and any(d.startswith("sweeping") for d in SO.describe(deep)), deep


@pytest.mark.parametrize("seconds", [0.65, 0.7, 1.0, 1.05, 1.2, 3.0])
def test_a_sound_that_moves_once_is_not_called_moving(seconds):
    """A decay stage, a swell, a filter that closes: each is over after one move, whatever the length of the audition."""
    t = np.arange(int(seconds * SR)) / SR
    for midi in (28, 36, 45, 57, 72):
        f0 = 440.0 * 2 ** ((midi - 69) / 12)
        still, sine = _saw(f0, seconds), 0.2 * np.sin(2 * np.pi * f0 * t)
        closing = sine + sum(0.2 / h * np.sin(2 * np.pi * f0 * h * t) * np.exp(-t * h / 1.5) for h in range(2, 12))
        for name, x in (("still", still), ("decay to a level", still * np.where(t < 0.4, 1 - 1.5 * t, 0.4)), ("swell", still * np.minimum(1.0, t / (0.8 * seconds))), ("closing", closing),
                        ("pluck", still * np.exp(-t / 0.12))):
            audio, on, off = _take(np.asarray(x, dtype=np.float32))
            moving = [d for d in SO.describe(SO.measure_deep(audio, SR, on, off, midi)) if "Hz" in d]
            assert moving == [], (midi, name, moving)
    t = np.arange(int(1.6 * SR)) / SR
    for name, level in (("one bump", 0.5 + 0.5 * np.exp(-((t - 0.96) / 0.16) ** 2)), ("falls to a level halfway", np.where(t < 0.8, 1 - 0.875 * t, 0.3))):
        for midi in (28, 45, 72):
            audio, on, off = _take((_saw(440.0 * 2 ** ((midi - 69) / 12), 1.6) * level).astype(np.float32))
            assert SO.measure_deep(audio, SR, on, off, midi)["level_mod_hz"] is None, (midi, name, "with its trend taken out it looks like two turns of a wave")


@pytest.mark.parametrize("rate", [2.5, 4.0, 7.0, 11.0])
def test_a_tremolo_is_named_with_its_rate(rate):
    t = np.arange(int(1.6 * SR)) / SR
    for midi in (33, 45, 60):
        for wave in (np.sin(2 * np.pi * rate * t), np.sign(np.sin(2 * np.pi * rate * t))):          # smooth, and on and off
            audio, on, off = _take((_saw(440.0 * 2 ** ((midi - 69) / 12), 1.6) * (0.7 + 0.3 * wave) * np.exp(-2 * t)).astype(np.float32))         # while it dies away
            deep = SO.measure_deep(audio, SR, on, off, midi)
            assert deep["level_mod_hz"] and abs(deep["level_mod_hz"] - rate) <= 0.1 * rate and deep["level_mod_strength"] > 0.5, (midi, deep["level_mod_hz"])


def test_bell_like_inharmonic_partials_are_described():
    t = np.arange(int(1.2 * SR)) / SR
    bell = (0.2 * (np.sin(2 * np.pi * 440 * t) + 0.7 * np.sin(2 * np.pi * 440 * 2.76 * t) + 0.5 * np.sin(2 * np.pi * 440 * 5.4 * t))).astype(np.float32)
    audio, on, off = _take(bell)
    deep = SO.measure_deep(audio, SR, on, off, 69)
    d = SO.describe(deep)
    assert deep["inharmonic_share"] > 0.18 and ("bell-like" in d or "metallic" in d), (deep["inharmonic_share"], d)


# --------------------------------------------------------------------------- what somebody asks for, in words

SOUNDS = {
    "murk": {"tags": ["dark", "sustained", "sub-heavy"], "roles": ["bass", "drone"], "descriptors": ["pure"]},
    "sheen": {"tags": ["bright", "instant attack", "decaying", "harmonic"], "roles": ["lead", "keys"], "descriptors": ["bell-like"]},
    "cloud": {"tags": ["slow attack", "sustained", "wide stereo", "moving"], "roles": ["pad"], "descriptors": ["warm", "detuned -45 cents"]},
    "hiss": {"tags": ["noisy", "very bright", "short"], "roles": ["fx"], "descriptors": ["breathy"]},
    "slab": {"tags": ["dark", "slow attack", "sustained", "static"], "roles": ["pad"], "descriptors": ["hollow"]},
    "felt": {"tags": ["warm", "instant attack", "decaying", "harmonic"], "roles": ["keys"], "descriptors": ["plucky"]},
}


@pytest.mark.parametrize("request_, best, not_first", [
    ("dark sustained bass", "murk", ()), ("not dark, bright lead", "sheen", ("murk",)), ("anything but dark", None, ("murk",)),
    ("a wide pad with a slow attack", "cloud", ()), ("pad without movement", "slab", ()), ("very bright and short", "hiss", ()),
    ("less bright keys", "felt", ()), ("not-so-bright keys", "felt", ()), ("keys - not bright - warm", "felt", ()), ("non-noisy lead", "sheen", ()),
    ("a not too dark pad", "cloud", ()), ("a wide, never dark pad", "cloud", ()), ("no-nonsense bass", "murk", ()), ("not too much bass", None, ("murk",)),
    ("not a pad", None, ("cloud", "slab")), ("keys, no bright lead", "felt", ()), ("without a dark pad or bass", None, ("murk", "cloud", "slab")),
    ("bright, no noise", "sheen", ("hiss",)), ("darker, with sub", "murk", ()), ("a bell", "sheen", ()), ("detuned", "cloud", ()),
    ("a subtle white texture", None, ("murk", "sheen")),
    ("less bright synth keys", "felt", ()), ("not too bright a pad", "cloud", ()), ("not that dark a pad", "cloud", ()), ("not like a pad", None, ("cloud", "slab")),
    ("not quite a pad", None, ("cloud", "slab")), ("not one of the pads", None, ("cloud", "slab")), ("not bass or a lead", None, ("murk", "sheen"))])
def test_the_rules_read_phrases_and_refusals(request_, best, not_first):
    ranked = [sound["name"] for _, sound in SO.local_rank([{"engine": "dna", "name": name, **sound} for name, sound in SOUNDS.items()], request_)]
    assert (best is None or ranked[0] == best) and ranked[0] not in not_first, ranked


def test_a_refusal_takes_the_instrument_with_it_only_when_it_is_about_it():
    for request_, asks, refuses in (("less boomy kick", "kick", "boomy"), ("not too harsh synth lead", "synth lead", "too harsh"), ("not as bright a brass pad", "brass pad", "as bright a"),
                                    ("not bell like keys", "keys", "bell like"), ("not a dark choir", "choir", "a dark"), ("less noisy hi-hats", "hi-hats", "noisy"), ("not too dark or thin strings", "strings", "too dark or thin"),
                                    ("not kick drum", "", "kick drum"), ("less kick", "", "kick"), ("not like pads", "", "like pads"), ("not really a pad", "", "really a pad"),
                                    ("not so much a pad", "", "so much a pad"), ("not synth brass", "", "synth brass"), ("no harsh lead", "", "harsh lead")):
        assert (SO.split_request(request_)[0].strip(), SO.split_request(request_)[1]) == (asks, refuses), request_
