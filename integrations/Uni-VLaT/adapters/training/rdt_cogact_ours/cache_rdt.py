"""Cache frozen RDT vision/text towers without altering training targets.

Run one process per GPU with distinct --rank/--world-size. READY is written only
by --finalize after every episode marker and the prompt embedding exist.
"""
import argparse
import hashlib
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image
import torch
from transformers import SiglipImageProcessor,SiglipVisionModel,AutoTokenizer,T5EncoderModel

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    for k in ['dataset','assets','models','out']: p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--rank',type=int,default=0); p.add_argument('--world-size',type=int,default=1)
    p.add_argument('--batch',type=int,default=12); p.add_argument('--finalize',action='store_true')
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    c=json.loads((a.assets/'training_contract.json').read_text()); info=json.loads((a.dataset/'meta/info.json').read_text())
    manifest_hash=sha(a.assets/'dataset_manifest.json')
    if a.finalize:
        assert (a.out/'language.npz').is_file()
        for eid in range(info['total_episodes']):
            marker=json.loads((a.out/f'episode_{eid:06d}.json').read_text())
            assert marker['dataset_manifest_sha256']==manifest_hash
            for name,checksum in marker['files'].items(): assert sha(a.out/name)==checksum,(name,'cache checksum')
        (a.out/'READY.json').write_text(json.dumps(dict(dataset_manifest_sha256=manifest_hash,
            vision_model='google/siglip-so400m-patch14-384',vision_revision='9fdffc58afc957d1a03a25b10dba0329ab15c2a3',
            text_model='google/t5-v1_1-xxl',text_revision='3db67ab1af984cf10548a73467f0e5bca2aaaeb2',
            prompt=c['prompt'],image_augmentation=False,vision_frozen=True,language_sha256=sha(a.out/'language.npz')),indent=2))
        print('[FEATURE_CACHE_VERIFIED]',flush=True); return
    torch.cuda.set_device(a.rank)
    device=torch.device('cuda',a.rank)
    if a.rank==0 and not (a.out/'language.npz').exists():
        path=a.models/'t5-v1_1-xxl'; assert (path/'VERIFIED_ASSETS.json').exists()
        tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
        model=T5EncoderModel.from_pretrained(path,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,local_files_only=True).to(device).eval()
        text=tok(c['prompt'],return_tensors='pt')
        with torch.inference_mode(): embedded=model(**{k:v.to(device) for k,v in text.items()}).last_hidden_state[0].float().cpu().numpy()
        np.savez(a.out/'language.npz',features=embedded,mask=text['attention_mask'][0].numpy())
        del model; torch.cuda.empty_cache()
    path=a.models/'siglip-so400m-patch14-384'; assert (path/'VERIFIED_ASSETS.json').exists()
    processor=SiglipImageProcessor.from_pretrained(path,local_files_only=True)
    model=SiglipVisionModel.from_pretrained(path,torch_dtype=torch.bfloat16,local_files_only=True).to(device).eval().requires_grad_(False)
    episodes=[json.loads(x) for x in (a.dataset/'meta/episodes.jsonl').read_text().splitlines()]
    for eid in range(a.rank,info['total_episodes'],a.world_size):
        marker=a.out/f'episode_{eid:06d}.json'
        if marker.exists():
            assert json.loads(marker.read_text())['dataset_manifest_sha256']==manifest_hash
            continue
        n=episodes[eid]['length']
        file=a.out/f'episode_{eid:06d}.npy'; meanfile=a.out/f'episode_{eid:06d}_pooled.npy'
        result=np.lib.format.open_memmap(file,mode='w+',dtype=np.float16,shape=(n,2,729,1152))
        pooled=np.lib.format.open_memmap(meanfile,mode='w+',dtype=np.float32,shape=(n,1152))
        paths=[a.dataset/info['video_path'].format(episode_chunk=eid//info['chunks_size'],episode_index=eid,
                                                 video_key='observation.images.ego_view_'+view) for view in ('left','right')]
        containers=[av.open(str(v)) for v in paths]
        iters=[iter(v.decode(video=0)) for v in containers]
        try:
            for start in range(0,n,a.batch):
                count=min(a.batch,n-start); images=[]
                for _ in range(count):
                    for stream in iters:
                        im=next(stream).to_image(); side=max(im.size)
                        canvas=Image.new('RGB',(side,side),tuple(int(v*255) for v in processor.image_mean))
                        canvas.paste(im,((side-im.width)//2,(side-im.height)//2)); images.append(canvas)
                x=processor(images=images,return_tensors='pt')['pixel_values'].to(device,dtype=torch.bfloat16)
                with torch.inference_mode(): features=model(x).last_hidden_state.float().reshape(count,2,729,1152)
                result[start:start+count]=features.cpu().numpy().astype(np.float16)
                pooled[start:start+count]=features.mean((1,2)).cpu().numpy()
            for stream in iters:
                assert next(stream,None) is None, (eid,'extra decoded video frames')
        finally:
            for container in containers: container.close()
        result.flush(); pooled.flush(); del result,pooled
        marker.write_text(json.dumps(dict(dataset_manifest_sha256=manifest_hash,frames=n,
                                         files={file.name:sha(file),meanfile.name:sha(meanfile)}),indent=2))
        print('[CACHE_EPISODE_DONE]',eid,n,flush=True)

if __name__=='__main__': main()
