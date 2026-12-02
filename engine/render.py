#!/usr/bin/env python3
"""Sample-only track renderer: all audible sources come from the pinned CC0 FLAC pack."""
import argparse, math, os
from pathlib import Path
import numpy as np
import soundfile as sf

SR, BPM, BARS = 44100, 150, 96
BEAT = 60.0 / BPM
BAR = BEAT * 4
DURATION = BAR * BARS

def find_sample(root, folder, tokens):
    matches = sorted(p for p in (root / folder).rglob("*.flac")
                     if all(t in p.name.lower() for t in tokens))
    if not matches:
        raise FileNotFoundError(f"Missing sample: {folder}, {tokens}")
    return matches[0]

def resample_audio(audio, target_length):
    if target_length <= 0 or len(audio) == 0:
        return np.zeros((max(0, target_length), audio.shape[1]), dtype=np.float32)
    positions = np.linspace(0, len(audio) - 1, target_length)
    old = np.arange(len(audio))
    return np.stack(
        [np.interp(positions, old, audio[:, channel]) for channel in range(audio.shape[1])],
        axis=1
    ).astype(np.float32)

def load(path):
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if rate != SR:
        audio = resample_audio(audio, round(len(audio) * SR / rate))
    peak = np.max(np.abs(audio), axis=1)
    ids = np.flatnonzero(peak > 0.002)
    if len(ids):
        audio = audio[max(0, ids[0]-100):min(len(audio), ids[-1]+101)]
    return audio

def pitch(audio, semitones):
    if not semitones: return audio
    ratio = 2 ** (semitones / 12)
    n = max(1, int(len(audio) / ratio))
    pos = np.linspace(0, len(audio)-1, n)
    old = np.arange(len(audio))
    return np.stack([np.interp(pos, old, audio[:, c]) for c in range(audio.shape[1])], axis=1).astype(np.float32)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    r = a.samples
    a.output.mkdir(parents=True, exist_ok=True)
    paths = {
        "kick": find_sample(r, "Drums/Kicks", ("kick", "punchy")),
        "kick2": find_sample(r, "Drums/Kicks", ("kick", "deep")),
        "snare": find_sample(r, "Drums/Snares", ("snare", "crack")),
        "clap": find_sample(r, "Drums/Claps", ("clap", "electronic")),
        "hat": find_sample(r, "Drums/Hats", ("hat", "closed", "electronic")),
        "openhat": find_sample(r, "Drums/Hats", ("hat", "open", "electronic")),
        "cowbell": find_sample(r, "Drums/Percussion", ("cowbell", "analog")),
        "shaker": find_sample(r, "Drums/Percussion", ("shaker",)),
        "bongo": find_sample(r, "Drums/Percussion", ("bongo", "high")),
        "bass": find_sample(r, "808s", ("808", "punchy")),
        "loop": find_sample(r, "Loops", ("trap",)),
        "riser": find_sample(r, "FX", ("riser",)),
        "down": find_sample(r, "FX", ("downlifter",)),
        "impact": find_sample(r, "FX", ("impact", "boom")),
    }
    s = {k: load(v) for k, v in paths.items()}
    total = int(DURATION * SR)
    mix = np.zeros((total, 2), dtype=np.float32)

    def put(key, sec, gain=1.0, pan=0.0, semis=0.0, limit=None):
        start = int(sec * SR)
        if start < 0 or start >= total: return
        clip = pitch(s[key], semis) if semis else s[key]
        if limit: clip = clip[:int(limit * SR)]
        end = min(total, start + len(clip))
        clip = clip[:end-start] * gain
        angle = (pan + 1) * math.pi / 4
        mix[start:end] += clip * np.array([math.cos(angle), math.sin(angle)], dtype=np.float32) * math.sqrt(2)

    loop_len = int(BAR * 4 * SR)
    loop = resample_audio(s["loop"], loop_len)
    loop = loop[:loop_len] if len(loop) >= loop_len else np.pad(loop, ((0, loop_len-len(loop)), (0, 0)))

    def part(b):
        if b < 8: return "intro"
        if b < 32: return "drop"
        if b < 48: return "verse"
        if b < 56: return "break"
        if b < 80: return "drop2"
        return "outro"

    for bar in range(BARS):
        kind, t = part(bar), bar * BAR
        if kind in ("drop", "drop2", "verse") and (kind != "verse" or bar % 2 == 0):
            put("loop", t, 0.11 if kind == "verse" else 0.16, -0.08)
        if kind in ("drop", "drop2", "verse"):
            notes = [0, 0, 3, 5, 0, 7, 5, 3]
            for beat in range(4):
                if beat == 1 and bar % 2: continue
                put("bass", t+beat*BEAT, 0.32 if kind == "verse" else 0.42,
                    semis=notes[(bar*2+beat) % 8], limit=BEAT*1.65)
            steps = [0, 6, 10, 14] if kind != "verse" else [0, 7, 12]
            for st in steps:
                if kind == "verse" and st == 12 and bar % 2: continue
                put("kick" if st % 2 == 0 else "kick2", t+st*BEAT/4, 0.54, -0.03, limit=0.22)
            for beat in (1, 3):
                put("clap", t+beat*BEAT, 0.39, 0.08, limit=0.24)
                put("snare", t+beat*BEAT, 0.25, -0.06, limit=0.22)
            for st in range(16):
                if st % 2 == 0 or (st in (7, 15) and bar % 2 == 0):
                    put("hat", t+st*BEAT/4, 0.10 if st % 4 else 0.15, 0.18, limit=0.10)
            for st in (3, 11): put("openhat", t+st*BEAT/4, 0.09, 0.28, limit=0.18)
            for st in (5, 13): put("shaker", t+st*BEAT/4, 0.09, -0.25, limit=0.13)
            if bar % 2 == 0: put("bongo", t+2.5*BEAT, 0.13, -0.35, limit=0.20)
            motif, pos = [0,3,7,5,3,10,7,5], [0.5,1.25,2,2.75,3.25,3.5,3.75,3.875]
            for i, note in enumerate(motif):
                if kind == "verse" and i > 3: continue
                put("cowbell", t+pos[i]*BEAT, 0.14 if kind == "verse" else 0.19, 0.32, note, 0.16)
        elif kind == "intro":
            if bar in (2,4,6): put("cowbell", t+2*BEAT, 0.11, 0.2, (bar % 3)*3, 0.2)
            if bar >= 4:
                for st in range(8,16,2): put("hat", t+st*BEAT/4, 0.07, 0.1, limit=0.08)
        elif kind == "break":
            if bar in (48,52): put("impact", t, 0.27, limit=1.4)
            for beat in (1,3): put("clap", t+beat*BEAT, 0.17, 0.1, limit=0.2)
            if bar % 2 == 0: put("cowbell", t+2*BEAT, 0.11, 0, 7, 0.18)
        if bar in (7,31,47,55,79): put("riser", t+BAR*2, 0.20, limit=BAR*2)
        if bar in (32,48,56,80): put("down", t, 0.22, limit=BAR*2)
        if bar in (8,32,56): put("impact", t, 0.31, limit=1.5)

    fi, fo = int(0.08*SR), int(3*SR)
    mix[:fi] *= np.linspace(0,1,fi,dtype=np.float32)[:,None]
    mix[-fo:] *= np.linspace(1,0,fo,dtype=np.float32)[:,None]
    mix = np.tanh(mix*1.12).astype(np.float32)
    peak = float(np.max(np.abs(mix)))
    if peak > 1e-8: mix *= 0.94/peak
    wav = a.output / "TWEENSLOP_001.wav"
    sf.write(wav, mix, SR, subtype="PCM_24")
    report = [
        "TWEENSLOP MUSIC LAB — SOURCE PROVENANCE",
        f"Tempo: {BPM} BPM | Duration: {DURATION:.2f} seconds | Length: {BARS} bars",
        "All audible musical material is sampled audio loaded from the pinned GitHub source pack.",
        "No browser audio, oscillator synthesis, or generated instrument waveforms were used.",
        "Source: https://github.com/august-byrne/phazite-sounds",
        "Commit: bd71faf5035e8aa278ebfe3f4dc68804ae7bc5ca",
        "License: CC0 1.0 Universal (as stated by source repository).", "",
        "Files used:"
    ]
    report.extend(f"- {k}: {v.relative_to(r)}" for k,v in paths.items())
    (a.output/"PROVENANCE.txt").write_text("\n".join(report)+"\n", encoding="utf-8")
    code = os.system(f'ffmpeg -y -hide_banner -loglevel error -i "{wav}" -codec:a libmp3lame -b:a 320k "{a.output / "TWEENSLOP_001.mp3"}"')
    if code != 0: raise RuntimeError("MP3 encoding failed")

if __name__ == "__main__":
    main()
