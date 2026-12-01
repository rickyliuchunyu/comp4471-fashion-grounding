"""Cold-encode one user query and one image's predicted regions in the frozen study format."""
import numpy as np
from PIL import Image
import torch

@torch.inference_mode()
def encode_query(encoder, query):
    if not query.strip():
        raise ValueError('Query must not be empty.')
    inputs=encoder._text_inputs([query]).to(encoder.device)
    outputs=encoder.model.text_model(**inputs,return_dict=True)
    ids=encoder.processor.tokenizer([query],padding=False,truncation=False)['input_ids'][0]
    special=set(encoder.processor.tokenizer.all_special_ids)
    usable=np.asarray([[i not in special for i in ids]],dtype=bool)
    if not usable.any():
        raise ValueError('Query must contain a lexical token.')
    end=np.flatnonzero(usable[0])[-1]+1
    hidden=outputs.last_hidden_state[:,:end].to(torch.float16)
    return encoder._normalized(outputs.pooler_output),hidden,torch.from_numpy(usable[:,:end].copy())

@torch.inference_mode()
def encode_regions(encoder,image,candidates):
    vectors=[];locals_=[];coverages=[]
    for start in range(0,len(candidates),12):
        items=candidates[start:start+12];crops=[];weights=[]
        for item in items:
            box=item.bbox_xyxy;crops.append(image.crop(box))
            mask=item.mask[box[1]:box[3],box[0]:box[2]]
            with Image.fromarray(mask.astype('uint8')*255) as raw:
                w=np.asarray(raw.resize((224,224),Image.Resampling.BOX),'float32')/255
            weights.append(w.reshape(14,16,14,16).mean((1,3)))
        try:
            inputs=encoder.processor.image_processor(images=crops,input_data_format='channels_last',return_tensors='pt')
        finally:
            for crop in crops:crop.close()
        outputs=encoder.model.vision_model(pixel_values=inputs.pixel_values.to(encoder.device),return_dict=True)
        states=outputs.last_hidden_state.cpu().numpy().reshape(len(items),14,14,768)
        vectors.append(encoder._normalized(outputs.pooler_output))
        weights=np.stack(weights); grid=[];cov=[]
        for i in range(4):
            for j in range(4):
                left,right,top,bottom=j*14//4,(j+1)*14//4,i*14//4,(i+1)*14//4
                h=states[:,top:bottom,left:right];w=weights[:,top:bottom,left:right]
                total=w.sum((1,2))[:,None]
                fg=(h*w[:,:,:,None]).sum((1,2))/np.maximum(total,1e-7)
                grid.append(np.where(total>0,fg,h.mean((1,2))))
                cov.append(w.mean((1,2)))
        locals_.append(np.stack(grid,1).astype('float16'));coverages.append(np.stack(cov,1))
    return np.vstack(vectors),torch.from_numpy(np.vstack(locals_)),torch.from_numpy(np.vstack(coverages))
