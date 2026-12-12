"""Prepare original paired images and frozen CLIP conditions."""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

DATA = Path(os.getenv('UIE_DATA', '/home/user/UnderWaterDataset'))
ROOT = Path('runs')
CLIP = 'assets/ViT-B-32.pt'


def save(obj, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)


def read_split(domain, split):
    folder = DATA / domain / split
    def index(name):
        files = sorted(p for p in (folder / name).iterdir()
                       if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
        return {p.stem: p for p in files}
    x, y = index('input'), index('GT')
    keys = sorted(x.keys() & y.keys())
    if len(keys) != len(x) or not keys:
        raise ValueError(f'Unpaired inputs in {folder}')
    def image(path):
        with Image.open(path) as im:
            return np.asarray(im.convert('RGB').resize((256, 256), Image.BILINEAR))
    def pair(k):
        return np.stack([image(x[k]), image(y[k])])
    v = np.empty((len(keys), 2, 256, 256, 3), dtype=np.uint8)
    with ThreadPoolExecutor(4) as pool:
        for i, row in enumerate(pool.map(pair, keys)):
            v[i] = row
    return torch.from_numpy(v).permute(0, 1, 4, 2, 3), keys


def clip_input(x):
    x = F.interpolate(x, (224, 224), mode='bicubic', align_corners=False).clamp(0, 1)
    mu = x.new_tensor([.48145466, .4578275, .40821073])
    sd = x.new_tensor([.26862954, .26130258, .27577711])
    return (x - mu[None, :, None, None]) / sd[None, :, None, None]


@torch.no_grad()
def embed(model, x):
    return F.normalize(model.encode_image(clip_input(x)).float(), dim=-1)


@torch.no_grad()
def prepare(domains):
    import clip
    model, _ = clip.load(CLIP, device='cuda', jit=False)
    model.eval()
    prompts = ['a clear underwater photograph with natural colors and fine details',
               'a murky underwater photograph with low contrast and color cast',
               'an oversaturated underwater photograph with exaggerated colors',
               'a blurry underwater photograph with indistinct edges']
    text = F.normalize(model.encode_text(clip.tokenize(prompts).cuda()).float(), dim=-1)
    for d in domains:
        for split in ['train', 'val', 'test']:
            path = ROOT / d / (split + '.pt')
            if path.exists():
                continue
            pairs, keys = read_split(d, split)
            print(d, split, len(keys), flush=True)
            # Only training conditions are cached. Final students see RGB only.
            cache = dict(images=pairs, keys=keys)
            if split == 'train':
                feats = []
                for batch in pairs.split(32):
                    x = batch.cuda().float().div_(255).flatten(0, 1)
                    feats.append(embed(model, x).view(len(batch), 2, -1).cpu())
                cache.update(clip=torch.cat(feats), prompts=prompts, text=text.cpu())
            save(cache, path)
            del cache, pairs
            print('saved', path, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('domains', nargs='+')
    prepare(p.parse_args().domains)
