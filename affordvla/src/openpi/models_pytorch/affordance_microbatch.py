"""Bound memory of the frozen original affordance teacher, preserving image/prompt order."""
import logging
import torch

class ChunkedAffordanceProcessor:
    """Use the original processor and affordance fusion encoder for each chunk.

    Only teacher inference is chunked. The student still makes one batch-64
    forward/backward/optimizer update. The original tensor is [5184,B,256].
    """
    def __init__(self, processor, micro_batch_size=1):
        if micro_batch_size < 1: raise ValueError('micro_batch_size must be positive')
        self.processor=processor
        self.micro_batch_size=micro_batch_size

    def set_image_batch(self, images):
        if not isinstance(images,list) or not images: raise ValueError('Expected nonempty image list')
        return {'images':images}

    @torch.no_grad()
    def set_text_prompt_batch(self, prompts, states):
        images=states['images']
        if len(prompts)!=len(images) or any(not isinstance(p,str) or not p.strip() for p in prompts):
            raise ValueError('Every image needs its own nonempty dataset affordance prompt')
        chunks=[]
        for start in range(0,len(images),self.micro_batch_size):
            stop=min(start+self.micro_batch_size,len(images))
            state=self.processor.set_image_batch(images[start:stop])
            output=self.processor.set_text_prompt_batch(prompts=prompts[start:stop],states=state)
            hidden=output['encoder_hidden_states']
            if tuple(hidden.shape)!=(5184,stop-start,256): raise ValueError(f'Unexpected affordance memory {hidden.shape}')
            if not torch.isfinite(hidden).all(): raise FloatingPointError('Non-finite teacher memory')
            chunks.append(hidden.detach().clone())
            del state,output,hidden
        return {'encoder_hidden_states':torch.cat(chunks,dim=1)}

def audit_gradients(student,projector,teacher):
    """Fail before the first update if training/freeze semantics are wrong."""
    if any(p.requires_grad or p.grad is not None for p in teacher.parameters()):
        raise AssertionError('Teacher must remain frozen')
    if any('lora' in name.lower() for name,_ in student.named_parameters()):
        raise AssertionError('Unexpected LoRA parameters')
    if not all(p.requires_grad for p in student.parameters()):
        raise AssertionError('Student must use full-parameter optimization')
    gradients=[p.grad for p in projector.parameters() if p.grad is not None]
    if not gradients or not all(torch.isfinite(g).all() for g in gradients):
        raise AssertionError('Projector gradients missing/nonfinite')
    if not any(torch.count_nonzero(g)>0 for g in gradients): raise AssertionError('Projector gradients all zero')
    logging.info('NOPE_GRADIENT_AUDIT passed: frozen teacher; full student; finite nonzero projector gradients')
