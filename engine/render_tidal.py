#!/usr/bin/env python3
"""Sample-only high-energy EDM/hardstyle arrangement from pinned CC0 GitHub samples."""
import argparse, math, os
from pathlib import Path
import numpy as np
import soundfile as sf

SR, BPM, BARS = 44100, 160, 64
BEAT = 60.0 / BPM
BAR = BEAT * 4
DURATION = BAR * BARS

def find(root, folder, name):
    p = root / folder / name
    if not p.is_file():
        raise FileNotFoundError(p)
    return p

def read(path):
    x, rate = sf.read(path, dtype="float32", always_2d=True)
    if rate != SR:
        n = max(1, round(len(x) * SR / rate))
        old = np.arange(len(x))
        pos = np.linspace(0, len(x)-1, n)
        x = np.stack([np.interp(pos, old, x[:,c]) for c in range(x.shape[1])], axis=1).astype(np.float32)
    peak = np.max(np.abs(x), axis=1)
    ids = np.flatnonzero(peak > 0.0015)
    if len(ids):
        x = x[max(0, ids[0]-64):min(len(x), ids[-1]+65)]
    return x

def transpose(x, semitones):
    if semitones == 0: return x
    n = max(1, int(len(x) / (2 ** (semitones/12))))
    pos = np.linspace(0, len(x)-1, n)
    old = np.arange(len(x))
    return np.stack([np.interp(pos, old, x[:,c]) for c in range(x.shape[1])], axis=1).astype(np.float32)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--samples",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args(); r=a.samples; a.output.mkdir(parents=True,exist_ok=True)
    files={
      "kick":("Drums/Kicks","Kick Electronic Hard.flac"),
      "kick2":("Drums/Kicks","Kick Punchy.flac"),
      "snare":("Drums/Snares","Snare Electronic.flac"),
      "clap":("Drums/Claps","Clap Electronic.flac"),
      "hat":("Drums/Hats","Hat Closed Electronic.flac"),
      "open":("Drums/Hats","Hat Open Electronic.flac"),
      "crash":("Drums/Cymbals","Crash Electronic.flac"),
      "bell":("Drums/Cymbals","Ride Bell.flac"),
      "cowbell":("Drums/Percussion","Cowbell Analog.flac"),
      "sub":("808s","Sub Bass C.flac"),
      "bass":("808s","808 Long F.flac"),
      "riser":("FX","Riser 4 Bars 128 BPM.flac"),
      "swell":("FX","Cymbal Swell.flac"),
      "down":("FX","Downlifter 2 Bars 128 BPM.flac"),
      "impact":("FX","Impact Boom.flac"),
      "whoosh":("FX","Whoosh Dark.flac"),
    }
    src={k:find(r,*v) for k,v in files.items()}
    s={k:read(v) for k,v in src.items()}
    total=int(DURATION*SR); mix=np.zeros((total,2),np.float32)
    def put(key,sec,gain=1.0,semi=0,pan=0.0,dur=None,reverse=False):
        start=int(sec*SR)
        if start<0 or start>=total:return
        x=transpose(s[key],semi)
        if reverse:x=x[::-1].copy()
        if dur is not None:x=x[:max(1,int(dur*SR))]
        end=min(total,start+len(x)); x=x[:end-start]
        angle=(pan+1)*math.pi/4
        mix[start:end]+=x*gain*np.array([math.cos(angle),math.sin(angle)],np.float32)*math.sqrt(2)
    # Original short arpeggio played by repitching actual bell/cowbell recordings.
    scale=[0,3,7,10,12,10,7,3]
    arp_times=[0.0,0.5,1.0,1.5,2.0,2.5,3.0,3.5]
    for bar in range(BARS):
        t=bar*BAR
        if bar<8: section="intro"
        elif bar<16: section="build"
        elif bar<40: section="drop"
        elif bar<48: section="break"
        elif bar<64: section="final"
        if section in ("intro","build","break"):
            if section=="intro":
                if bar in (2,4,6): put("bell",t+BEAT*2,0.14,scale[bar%8],0.2,0.45)
                if bar>=4:
                    for q in range(8,16,2): put("hat",t+q*BEAT/4,0.08,0,0.2,0.08)
            elif section=="build":
                for q in range(16):
                    put("hat",t+q*BEAT/4,0.07+0.006*q,0,0.15,0.07)
                for q in range(4): put("kick2",t+q*BEAT,0.26+q*0.04,0,0,0.18)
                for i,bt in enumerate(arp_times):
                    put("bell",t+bt*BEAT,0.13+i*0.008,scale[(i+bar)%8],0.18,0.28)
            else:
                if bar in (40,44): put("impact",t,0.30,0,0,1.2)
                for i,bt in enumerate(arp_times):
                    if i%2==0: put("cowbell",t+bt*BEAT,0.13,scale[i],-0.18,0.24)
        if section in ("drop","final"):
            # Four-on-the-floor hardstyle kick pattern, with a sampled bass layer.
            for q in range(4):
                put("kick",t+q*BEAT,0.78 if section=="final" else 0.70,0,0,0.32)
                if q in (0,2): put("sub",t+q*BEAT,0.28,-12 if q==2 else 0,0,0.34)
            # Backbeat accents and driving offbeat hats.
            for q in (1,3):
                put("snare",t+q*BEAT,0.34,0,-0.05,0.22)
                put("clap",t+q*BEAT,0.18,0,0.08,0.18)
            for q in range(8):
                put("hat",t+q*BEAT/2,0.12 if q%2 else 0.17,0,0.24 if q%2 else -0.2,0.09)
            for q in (1,3):
                put("open",t+q*BEAT,0.12,0,0.3,0.22)
            # Melodic hook: entirely repitched one-shot samples, no synthesized tones.
            for i,bt in enumerate(arp_times):
                note=scale[(i+(bar//2))%8]
                key="bell" if i%2==0 else "cowbell"
                put(key,t+bt*BEAT,0.22 if section=="final" else 0.18,note,(-0.35 if i%2==0 else 0.35),0.34)
            # Bass sample accents follow the hook's root movement.
            if bar%2==0:
                put("bass",t,0.26,0,0,0.55)
            if bar%4==3: put("crash",t+3.7*BEAT,0.18,0,0.1,0.65)
        # Long transitions are source samples, not generated noise.
        if bar in (7,15,39,47,63):
            put("riser",t+BAR-4*BEAT,0.18,0,0,4*BEAT)
            put("swell",t+BAR-2*BEAT,0.16,0,0.1,2*BEAT)
        if bar in (8,16,40,48): put("impact",t,0.36,0,0,1.5)
        if bar in (16,48): put("whoosh",t-BEAT,0.18,0,0,2*BEAT)
        if bar in (40,): put("down",t,0.25,0,0,2*BAR)
    # Fade and conservative peak control.
    fadein=int(0.06*SR); fadeout=int(2.5*SR)
    mix[:fadein]*=np.linspace(0,1,fadein,dtype=np.float32)[:,None]
    mix[-fadeout:]*=np.linspace(1,0,fadeout,dtype=np.float32)[:,None]
    mix=np.tanh(mix*1.05).astype(np.float32)
    peak=float(np.max(np.abs(mix)))
    if peak>1e-8: mix*=0.94/peak
    wav=a.output/"TIDAL_STYLE_001.wav"
    sf.write(wav,mix,SR,subtype="PCM_24")
    report=[
      "TIDAL STYLE — SAMPLE PROVENANCE",
      f"Tempo: {BPM} BPM | Duration: {DURATION:.2f} seconds | Bars: {BARS}",
      "Original high-energy EDM/hardstyle arrangement; not a copy of the Tidal Wave track.",
      "Every audible source is a pre-recorded audio sample from the pinned GitHub pack.",
      "Only editing used: trimming, time placement, pitch shifting, gain, panning, fades and mixing.",
      "No oscillator, browser audio, or generated instrument waveforms.",
      "Source: https://github.com/august-byrne/phazite-sounds",
      "Commit: bd71faf5035e8aa278ebfe3f4dc68804ae7bc5ca",
      "License: CC0 1.0 Universal (source repository declaration).","",
      "Samples:"
    ]
    report.extend(f"- {k}: {v[0]}/{v[1]}" for k,v in files.items())
    (a.output/"PROVENANCE.txt").write_text("\n".join(report)+"\n",encoding="utf-8")
    code=os.system(f'ffmpeg -y -hide_banner -loglevel error -i "{wav}" -codec:a libmp3lame -b:a 320k "{a.output / "TIDAL_STYLE_001.mp3"}"')
    if code!=0: raise RuntimeError("MP3 encoding failed")

if __name__=="__main__": main()
