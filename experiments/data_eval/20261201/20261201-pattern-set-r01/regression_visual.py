"""Render changed selections in English on the archived annotated MHP development draft."""
import argparse
import json
from pathlib import Path
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from fashion_grounding.data.schema import decode_mask
from fashion_grounding.grounding.inputs import CandidatePack
from regression import development_config, load_json


def font(size):
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', size)


def tint(image, mask, color):
    foreground = Image.fromarray(np.uint8(mask) * 255)
    pixels = Image.composite(Image.blend(image, Image.new('RGB', image.size, color), .48), image, foreground)
    outline = Image.fromarray(np.uint8(np.asarray(foreground.filter(ImageFilter.MaxFilter(5))) > np.asarray(foreground.filter(ImageFilter.MinFilter(5)))) * 255)
    return Image.composite(Image.new('RGB', image.size, color), pixels, outline)


def run(path):
    data = load_json(path)['rows']
    changed = [r for r in data if r['language']=='en' and r['baseline_choice'] != r['adapted_choice']]
    if not changed:
        print('No changed English draft queries.'); return
    ordered = sorted(changed, key=lambda r: (r['baseline_correct'], not r['adapted_correct'], r['case'], r['query']))
    examples = [ordered[0]]
    failures = [r for r in ordered if not r['adapted_correct']]
    if failures and failures[0] != examples[0]:
        examples.append(failures[0])
    elif len(ordered)>1:
        examples.append(ordered[-1])
    cfg = development_config()['mhp_combo']
    pack = CandidatePack(cfg['candidates'])
    anns = {a['id']:a for a in load_json(Path(cfg['annotations']))['annotations']}
    tile = 285
    output = Image.new('RGB', (tile*3, 45+len(examples)*(tile+53)+33), 'white')
    draw = ImageDraw.Draw(output)
    draw.text((12,10), 'MHP v2 development / bilingual pattern draft', font=font(20), fill='black')
    color = {'target':'#0c9c7f','baseline':'#217ab3','adapted':'#9a52b4'}
    for group,row in enumerate(examples):
        y=45+group*(tile+53)
        draw.text((12,y), f"Case {row['case']:02d} | {row['query']} | image {row['image_id']}", font=font(15), fill='black')
        source, candidates = pack.load(row['image_id'])
        masks={c.candidate_id:c.mask for c in candidates}
        with source:
            photo=source.convert('RGB')
        masks_by_panel=[('target','Draft target',decode_mask(anns[row['target_instance_id']]['segmentation'], photo.height, photo.width)),
                        ('baseline','Original / ' + ('correct' if row['baseline_correct'] else 'miss'),masks[row['baseline_choice']]),
                        ('adapted','Updated / ' + ('correct' if row['adapted_correct'] else 'miss'),masks[row['adapted_choice']])]
        for index,(key,title,mask) in enumerate(masks_by_panel):
            image=tint(photo, mask,color[key])
            image.thumbnail((tile-8,tile-8))
            output.paste(image,(index*tile+(tile-image.width)//2, y+25+(tile-image.height)//2))
            draw.text((index*tile+8,y+25+tile),title,font=font(15),fill=color[key])
    draw.text((10,output.height-24),'Predicted S0 candidates. Draft target labels pending independent human review.',font=font(14),fill='#353535')
    dest = path.parent / 'mhp-draft-changed.jpg'
    output.save(dest, quality=93)
    print(dest)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('evaluation',type=Path)
    run(p.parse_args().evaluation)

