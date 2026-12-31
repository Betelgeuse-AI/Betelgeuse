"""Reconstruct the recorded Pi stream at its original wall-clock speed."""
import bisect
import io
import json
import math
from pathlib import Path
import random
import re
import subprocess as sp
import tempfile
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
raw = json.loads((HERE / 'stream.json').read_text())
prompt = raw['request']['messages'][-1]['content'][0]['text']
events = raw['events']
end = raw['elapsed']
counts, text, times, rates = [], [], [], []
body = ''
for t, item in events:
    for c in item['choices']:
        body += c['delta'].get('content') or ''
    if 'timings' not in item:
        continue
    n = item['timings']['predicted_n']
    if counts and counts[-1] == n:
        continue
    times.append(t)
    text.append(body)
    counts.append(n)
    j = bisect.bisect_left(counts, n - 16)
    rates.append(16 / (t-times[j]) if counts[j] == n-16 else None)
assert counts[-1] == events[-1][1]['usage']['completion_tokens'] and body.endswith('```')
peak = max(r for r in rates if r)
mean = (counts[-1]-counts[0]) / (times[-1]-times[0])
print('TTFT', times[0], 'elapsed', end, 'tokens', counts[-1], 'mean', mean, 'peak16', peak, flush=True)
FPS, W, H = 60, 1920, 1080
bg, fg, muted, gold, mint = '#0b0d11', '#f4f3ee', '#a5acba', '#ffb36a', '#89dfb8'
base = Image.new('RGB', (W,H), bg)
pattern = Image.open(ROOT / 'media/matmul.png').convert('L').resize((1920,1080))
base = Image.blend(base, Image.merge('RGB', (pattern,)*3), 0.014)


def svg(path, size):
    return Image.open(io.BytesIO(sp.check_output(['rsvg-convert', '-w', str(size), path]))).convert('RGBA')


logo = svg(ROOT / 'assets/betelgeuse-brand-dark.svg', 180)
pi = svg(HERE / 'pi.svg', 82)
fonts = {}


def put(im, xy, s, size=29, color=fg, anchor='lm', family='mono'):
    key = size, family
    if key not in fonts:
        name = 'JetBrainsMono Nerd Font Mono' if family == 'mono' else 'Noto Sans:style=Bold'
        path = sp.check_output(['fc-match', '-f', '%{file}', name], text=True)
        fonts[key] = ImageFont.truetype(path, size)
    ImageDraw.Draw(im).text(xy, s, fill=color, font=fonts[key], anchor=anchor)


def center(im, y, s, size, color=fg, family='bold'):
    put(im, (960, y), s, size, color, 'mm', family)


intro = base.copy()
intro.paste(logo, (870,180), logo)
center(intro, 427, 'B E T E L G E U S E', 48, gold)
center(intro, 587, '95 billion parameters.', 95)
center(intro, 718, '12 GB VRAM.', 95)
closing = base.copy()
closing.paste(logo, (870,95), logo)
for y, s, size, color in [(337, 'NemoChonk Nano 95B-A7B', 74, fg), (447, 'RCO IQ2_XXS', 48, gold),
                           (581, 'RTX 3060 · 12 GB VRAM', 40, fg), (645, '16 GB system RAM', 40, fg),
                           (763, 'No speculative decoding.', 37, mint), (915, 'Betelgeuse v0.10.2', 31, muted)]:
    center(closing, y, s, size, color)
intro.save(HERE / 'thumbnail.png')
terminal = base.copy()
shadow = Image.new('L', (W,H))
ImageDraw.Draw(shadow).rounded_rectangle((151,102,1769,886), 30, fill=205)
terminal.paste('#000000', (0,0,W,H), shadow.filter(ImageFilter.GaussianBlur(32)))
d = ImageDraw.Draw(terminal)
d.rounded_rectangle((150,75,1770,862), 24, fill='#14171c', outline='#444752', width=2)
d.rounded_rectangle((152,77,1768,141), 22, fill='#25282e')
d.rectangle((152,113,1768,141), fill='#25282e')
for j, c in enumerate(['#ff6059','#fdbd44','#31c94c']):
    x = 194+36*j
    d.ellipse((x-11,98,x+11,120),fill=c)
center(terminal,109,'pi   /   local session',25,'#d3d6df','mono')
mark = logo.resize((64,64))
terminal.paste(mark,(157,5),mark)
put(terminal,(229,36),'BETELGEUSE    /    v0.10.2',21,muted)
put(terminal,(1752,36),'RTX 3060    /    12 GB',21,muted,'rm')
center(terminal,1020,'Demo generated live with NemoChonk Nano IQ2_XXS.',23,muted,'mono')
terminal.paste(pi,(181,146),pi)
put(terminal,(257,187),'pi  '+raw['pi'],29,gold)
put(terminal,(1715,187),'nemochonk  /  IQ2_XXS   •   local',25,muted,'rm')
d.line((202,233,1716,233),fill='#353945',width=2)
put(terminal,(205,281),'›',38,gold)
d.line((202,328,1716,328),fill='#353945',width=2)
for x,title in [(196,'ELAPSED'),(544,'TOK/S   /   LAST 16'),(1035,'TOKENS'),(1374,'FIRST TOKEN')]:
    put(terminal,(x,903),title,19,muted)

rng = random.Random(48)
keys = [4.9]
for ch in prompt[1:]:
    keys.append(keys[-1]+rng.uniform(.039,.104)+(.06 if ch==' ' else 0))
start = keys[-1]+.58
finish = start+end+3.3
length = finish+4.2


def ease(x):
    x = min(1,max(0,x))
    return x*x*(3-2*x)


def frame(t):
    if t < 3.35:
        return Image.blend(base, intro, ease(t/.5)*ease((3.35-t)/.43))
    if t >= finish:
        return Image.blend(base, closing, ease((t-finish)/.5)*ease((length-t)/.45))
    im = terminal.copy()
    elapsed = min(end,max(0,t-start))
    i = bisect.bisect_right(times, elapsed)-1
    typed = prompt[:bisect.bisect_right(keys,t)]
    put(im,(249,280),typed + ('▏' if t < start else ''),32)
    if t >= start and i < 0:
        put(im,(210,393),'Processing prompt' + '.'*(1+int(4*elapsed)%3),29,muted)
    if i >= 0:
        rows = text[i].split('\n')
        size = min(32, 457//max(1,len(body.split('\n'))))
        for j, line in enumerate(rows):
            put(im,(215,365+j*(size+3)),line,size,gold if line.startswith('```') else (mint if 'let ' in line else fg))
    rate = next((v for v in reversed(rates[:i+1]) if v),None)
    put(im,(196,953),f'{elapsed:05.2f} s',40)
    put(im,(544,953),f'{rate:.2f}' if rate else '--',40,mint)
    put(im,(1035,953),str(counts[i] if i>=0 else 0),40)
    put(im,(1374,953),f'{times[0]:.3f} s' if i>=0 else '--',40)
    if elapsed == end:
        put(im,(1708,812),f'{mean:.2f} avg   /   {peak:.2f} peak tok/s',24,mint,'rm')
    if t < 5.35:
        u = ease((t-3.52)/.91)
        x,y = int(1530-860*u),int(597-318*u+32*math.sin(math.pi*u))
        dr = ImageDraw.Draw(im)
        if 4.43 < t < 4.73:
            r = int((t-4.43)*104)
            dr.ellipse((x-r,y-r,x+r,y+r),outline=muted,width=2)
        dr.polygon([(x+a,y+b) for a,b in [(0,0),(1,31),(8,24),(15,37),(21,34),(14,21),(25,21)]],fill='white',outline='black',width=2)
    return Image.blend(base, im, ease((t-3.35)/.4)*ease((finish-t)/.45))


with tempfile.TemporaryDirectory() as tmp:
    fs = 48000
    sound = np.zeros(int(fs*length))
    noise = np.random.default_rng(49)
    for at in [4.43,*keys,start]:
        a = int(at*fs)
        x = np.arange(3000)/fs
        thud = np.sin(2*np.pi*rng.uniform(240,460)*x)*np.exp(-95*x)
        click = np.convolve(noise.normal(size=len(x)),[.2,.5,.3],mode='same')*np.exp(-220*x)
        sound[a:a+len(x)] += (.082 if at in (start,4.43) else .045)*(click+.53*thud)
    with wave.open(tmp+'/keys.wav','wb') as f:
        f.setparams((1,2,fs,0,'NONE',''))
        f.writeframes((sound*32767).astype('<i2').tobytes())
    cmd = ['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24','-s','1920x1080','-r','60','-i','-',
           '-i',tmp+'/keys.wav','-c:v','libx264','-threads','5','-preset','veryfast','-crf','15','-pix_fmt','yuv420p',
           '-c:a','aac','-b:a','160k','-movflags','+faststart',str(HERE/'demo.mp4')]
    with sp.Popen(cmd, stdin=sp.PIPE) as encoder:
        for n in range(math.ceil(length*FPS)):
            encoder.stdin.write(frame(n/FPS).tobytes())
    assert encoder.returncode == 0
