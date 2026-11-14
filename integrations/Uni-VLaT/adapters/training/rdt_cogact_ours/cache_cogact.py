"""Cache exact official CogACT image transforms, NOT frozen neural features."""
import argparse
import hashlib
import json
from pathlib import Path

import av
import numpy as np
import torch

from .cogact_policy import make_vision


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser()
    for k in ('dataset','assets','out','repo','openvla_repo'):
        p.add_argument('--'+k.replace('_','-'),type=Path,required=True)
    p.add_argument('--rank',type=int,default=0); p.add_argument('--world-size',type=int,default=4)
    p.add_argument('--finalize',action='store_true')
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True); torch.set_num_threads(2)
    info=json.loads((a.dataset/'meta/info.json').read_text())
    manifest=sha(a.assets/'dataset_manifest.json')
    if a.finalize:
        for eid in range(info['total_episodes']):
            marker=json.loads((a.out/f'episode_{eid:06d}.json').read_text())
            assert marker['dataset_manifest_sha256']==manifest
            for name,h in marker['files'].items(): assert sha(a.out/name)==h
        (a.out/'READY.json').write_text(json.dumps(dict(dataset_manifest_sha256=manifest,
            transform='official DinoSigLIP 224 resize-naive, both current stereo views',
            augmentation=False, source_sha256=sha(__file__)),indent=2))
        print('[COGACT_IMAGE_CACHE_VERIFIED]',flush=True); return
    vision=make_vision(a.repo,a.openvla_repo); transform=vision.image_transform
    print('[OFFICIAL_IMAGE_TRANSFORM]',transform,flush=True)
    del vision
    episodes=[json.loads(x) for x in (a.dataset/'meta/episodes.jsonl').read_text().splitlines()]
    for eid in range(a.rank,info['total_episodes'],a.world_size):
        marker=a.out/f'episode_{eid:06d}.json'
        if marker.exists():
            assert json.loads(marker.read_text())['dataset_manifest_sha256']==manifest
            continue
        n=episodes[eid]['length']; files={k:a.out/f'episode_{eid:06d}_{k}.npy' for k in ('dino','siglip')}
        arrays={k:np.lib.format.open_memmap(f,mode='w+',dtype=np.float16,shape=(n,2,3,224,224)) for k,f in files.items()}
        for view_id,view in enumerate(('left','right')):
            file=a.dataset/info['video_path'].format(episode_chunk=eid//info['chunks_size'],episode_index=eid,
                                                    video_key='observation.images.ego_view_'+view)
            with av.open(str(file)) as container:
                count=0
                for t,frame in enumerate(container.decode(video=0)):
                    assert t<n
                    pixels=transform(frame.to_image())
                    for k in arrays: arrays[k][t,view_id]=pixels[k].numpy().astype(np.float16)
                    count+=1
                assert count==n
        for arr in arrays.values(): arr.flush()
        del arrays
        marker.write_text(json.dumps(dict(dataset_manifest_sha256=manifest,frames=n,
                          files={f.name:sha(f) for f in files.values()}),indent=2))
        print('[COGACT_IMAGE_EPISODE_DONE]',eid,n,flush=True)

if __name__=='__main__': main()
