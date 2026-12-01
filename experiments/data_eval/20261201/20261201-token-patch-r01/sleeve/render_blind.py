import sys,json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw,ImageOps,ImageFont
root=Path('/root/autodl-tmp/fashion-grounding');wp=root/'workspaces/grounding';sys.path[:0]=[str(wp/'src')]
from fashion_grounding.data.schema import decode_mask,mask_box,safe_path
p=Path('new-pairs.json');data=json.loads(p.read_bytes());raw=root/'shared/processed/fp_train_full_eligible_v1'
for panel in range(2):
 out=Image.new('RGB',(920,1220),'#fafafa');d=ImageDraw.Draw(out)
 font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
 for j,pair in enumerate(data['pairs'][panel*5:panel*5+5]):
  y=244*j; rs=pair['rows']; im=Image.open(safe_path(raw,rs[0]['image']['file_name'])).convert('RGB')
  for k in range(3):
   if k==0:tile=im.copy()
   else:
    mask=decode_mask(rs[k-1]['segmentation'],im.height,im.width)
    box=mask_box(mask); tile=im.crop(box)
    m=Image.fromarray((mask*255).astype('uint8')).crop(box)
    tile=Image.composite(tile,Image.blend(tile,Image.new('RGB',tile.size,'white'),.78),m)
   tile.thumbnail((296,218));out.paste(tile,(6+303*k+(296-tile.width)//2,y+20))
  d.text((8,y+2),f"Case {j+1+panel*5:02}  |  image {pair['image_id']}                         A                                       B",font=font,fill='black')
 out.save(f'blind-sheet-{panel+1}.jpg',quality=90)
