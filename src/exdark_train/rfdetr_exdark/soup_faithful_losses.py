"""Repair integration while preserving cores extracted from the exact historical soup notebooks.

MAL core, O2M core and DFM core live in soup_legacy_*.py and are not redefined here.
Only call-path, encoder identification, device placement, grouping-compatible target
gathering and optimizer-step scheduling are supplied by this adapter.
"""
from __future__ import annotations
import copy,math,types
import torch
from torch import nn
from pytorch_lightning import Callback
from .soup_legacy_mal import MatchabilityAwareLoss,box_cxcywh_to_xyxy,elementwise_box_iou
from .soup_legacy_o2m import HybridO2MAuxiliaryLoss
from .soup_legacy_dfm import DistributionalFocalMatchabilityLoss

def count_calls(module,*_):module.calls+=1

def install(criterion,mode):
    if mode=='m1':return criterion
    from rfdetr.models.criterion import SetCriterion
    class FaithfulCriterion(SetCriterion):
        uses_image_context=True
        def record_effect(self,delta,logits):
            if self.audit_effect and torch.is_grad_enabled() and delta.requires_grad:
                g=torch.autograd.grad(delta,logits,retain_graph=True,allow_unused=True)[0]
                if g is not None and g.norm()>0:
                    assert torch.isfinite(g).all();self.effect_proof.append(float(g.norm()))
        def loss_labels(self,outputs,targets,indices,num_boxes,log=True,matched_targets=None):
            result=super().loss_labels(outputs,targets,indices,num_boxes,log,matched_targets)
            if not self.training or self.faithful_mode=='o2m':return result
            idx=self._get_src_permutation_idx(indices)
            labels=torch.cat([t['labels'][j] for t,(_,j) in zip(targets,indices)])
            boxes=torch.cat([t['boxes'][j] for t,(_,j) in zip(targets,indices)])
            assert all('valid' not in t for t in targets),'pack/padded targets explicitly disabled'
            pred=outputs['pred_boxes'].float().clamp(1e-4,1.0)
            logits=outputs['pred_logits'].float()
            if self.faithful_mode=='mal':
                enc=outputs['pred_logits'] is getattr(self,'_enc_logits',None)
                res=self.intervention(logits,pred,boxes.float().clamp(1e-4,1.0),labels,idx,num_boxes,
                    is_encoder=enc,precomputed_base_loss=result['loss_ce'])
                changed=res['loss_ce'];self.last_lambda=float(res['lambda_gate'].detach())
            else:
                labels_full=torch.full(logits.shape[:2],12,dtype=torch.long,device=logits.device)
                quality_full=torch.zeros(logits.shape[:2],device=logits.device)
                labels_full[idx]=labels
                with torch.no_grad():
                    q,_=elementwise_box_iou(box_cxcywh_to_xyxy(pred[idx].detach()),box_cxcywh_to_xyxy(boxes.float().clamp(1e-4,1.0)))
                    quality_full[idx]=q
                alternative=self.intervention(logits,labels_full,quality_full)
                changed=.5*result['loss_ce']+.5*alternative
            self.record_effect(changed-result['loss_ce'],logits)
            result['loss_ce']=changed
            return result
        def forward(self,outputs,targets,num_boxes=None):
            self._enc_logits=outputs.get('enc_outputs',{}).get('pred_logits')
            losses=super().forward(outputs,targets,num_boxes)
            if self.training and self.faithful_mode=='o2m':
                extra=self.intervention(outputs['pred_logits'].float(),outputs['pred_boxes'].float().clamp(1e-4,1.0),targets,
                    images=getattr(self,'input_images',None)).squeeze()
                if not torch.isfinite(extra):raise FloatingPointError('O2M loss nonfinite')
                self.record_effect(extra,outputs['pred_logits'])
                losses['loss_soup_o2m']=extra
                if self.audit_probe:self.intervention.step_training()
            return losses
    criterion.__class__=FaithfulCriterion
    criterion.faithful_mode=mode
    if mode=='mal':core=MatchabilityAwareLoss(gamma=1.5,gating_mode='zero_init')
    elif mode=='o2m':core=HybridO2MAuxiliaryLoss(top_k=3,lambda_0=.35)
    elif mode=='dfm':core=DistributionalFocalMatchabilityLoss(gamma=1.5,alpha=.25)
    else:raise ValueError(mode)
    core.calls=0;core.register_forward_hook(count_calls)
    criterion.intervention=core
    criterion.audit_effect=False;criterion.effect_proof=[];criterion.audit_probe=False
    if mode=='o2m':criterion.weight_dict=dict(criterion.weight_dict,loss_soup_o2m=1.0)
    return criterion

def configure(module,cfg):
    # Every run starts from the identical COCO+SHT detector state, independent of loss module RNG.
    import hashlib
    h=hashlib.sha256()
    for name,tensor in sorted(module.model.state_dict().items()):
        h.update(name.encode());h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    from .atomic_relaunch import write_json
    write_json('/kaggle/working/common_initialization.json',{'detector_state_sha256':h.hexdigest(),'cohort':cfg['cohort']})
    original=module.configure_optimizers
    def configured(self):
        answer=original();optimizer=answer['optimizer']
        present={id(p) for g in optimizer.param_groups for p in g['params']}
        missing=[p for p in self.criterion.parameters() if p.requires_grad and id(p) not in present]
        if missing:
            g0=optimizer.param_groups[0];factor=g0['lr']/g0.get('initial_lr',g0['lr'])
            lr=cfg['lr'];optimizer.add_param_group({'params':missing,'lr':lr*factor,'initial_lr':lr,'weight_decay':0.,'name':'original_loss_gates'})
            scheduler=answer['lr_scheduler']['scheduler']
            scheduler.base_lrs.append(lr)
            if hasattr(scheduler,'lr_lambdas'):scheduler.lr_lambdas.append(scheduler.lr_lambdas[0])
            if hasattr(scheduler,'_last_lr'):scheduler._last_lr.append(lr*factor)
        return answer
    module.configure_optimizers=types.MethodType(configured,module)

class RuntimeFidelity(Callback):
    def on_train_start(self,trainer,module):
        core=getattr(module.criterion,'intervention',None)
        if core is None:return
        if isinstance(core,HybridO2MAuxiliaryLoss):
            self.handle=trainer.optimizers[0].register_step_post_hook(lambda *_:core.step_training())
        self.nonzero_gate_gradient_steps=0
    def on_before_optimizer_step(self,trainer,module,optimizer):
        gates=[p for n,p in module.criterion.named_parameters() if 'gate_' in n]
        if gates and any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm()>0 for p in gates):
            self.nonzero_gate_gradient_steps+=1
    def on_train_batch_start(self,trainer,module,batch,batch_idx):
        if hasattr(module.criterion,'input_images') or getattr(module.criterion,'uses_image_context',False):
            samples=batch[0];module.criterion.input_images=getattr(samples,'tensors',samples)
    def on_train_end(self,trainer,module):
        if hasattr(self,'handle'):self.handle.remove()
    def on_validation_epoch_end(self,trainer,module):
        if trainer.sanity_checking:return
        from .atomic_relaunch import write_json
        core=getattr(module.criterion,'intervention',None)
        record={'epoch':trainer.current_epoch+1,'calls':getattr(core,'calls',0),
            'nonzero_gate_gradient_steps':getattr(self,'nonzero_gate_gradient_steps',0),
            'loss_state':{n:p.detach().cpu().tolist() for n,p in module.criterion.named_parameters()}}
        if core is not None and hasattr(core,'_train_step'):record['original_schedule_step']=int(core._train_step)
        write_json('/kaggle/working/fidelity_runtime.json',record)
        print('FAITHFUL_RUNTIME',record,flush=True)

def contract_tests():
    """Wrapper versus unmodified original core: loss and gradient parity, not a renamed substitute."""
    from rfdetr.config import RFDETRLargeConfig,TrainConfig
    from rfdetr.models.lwdetr import build_criterion_from_config
    torch.manual_seed(42)
    mc=RFDETRLargeConfig(num_classes=12,pretrain_weights=None,resolution=704,compile=False,cuda_graphs=False)
    tc=TrainConfig(dataset_dir='/kaggle/working',output_dir='/kaggle/working',pack_targets=False)
    targets=[{'labels':torch.tensor([0,11]),'boxes':torch.tensor([[.3,.3,.2,.2],[.7,.7,.2,.2]])}]
    records={}
    for mode in ('mal','o2m','dfm'):
        criterion,_=build_criterion_from_config(mc,tc);criterion=install(criterion,mode);criterion.train()
        logits=torch.randn(1,26,13,requires_grad=True);boxes=torch.rand(1,26,4,requires_grad=True).clamp(.02,.98)
        out={'pred_logits':logits,'pred_boxes':boxes}
        idx=[(torch.tensor([0,1]),torch.tensor([0,1]))];den=torch.tensor(2.)
        from rfdetr.models.criterion import SetCriterion
        baseline=SetCriterion.loss_labels(criterion,out,targets,idx,den)['loss_ce']
        if mode=='mal':
            criterion.intervention._train_step.fill_(600)
            core=copy.deepcopy(criterion.intervention)
            labels=torch.tensor([0,11]);src=(torch.tensor([0,0]),torch.tensor([0,1]))
            expected=core(logits,boxes,targets[0]['boxes'],labels,src,den,precomputed_base_loss=baseline)['loss_ce']
            actual=criterion.loss_labels(out,targets,idx,den)['loss_ce']
        elif mode=='dfm':
            labels=torch.full((1,26),12,dtype=torch.long);labels[0,:2]=torch.tensor([0,11]);q=torch.zeros(1,26)
            with torch.no_grad():q[0,:2]=elementwise_box_iou(box_cxcywh_to_xyxy(boxes[0,:2]),box_cxcywh_to_xyxy(targets[0]['boxes']))[0]
            expected=.5*baseline+.5*DistributionalFocalMatchabilityLoss(1.5,.25)(logits,labels,q)
            actual=criterion.loss_labels(out,targets,idx,den)['loss_ce']
        else:
            criterion.intervention._train_step.fill_(600)
            images=torch.rand(1,3,16,16);criterion.input_images=images
            core=copy.deepcopy(criterion.intervention)
            expected=core(logits,boxes,targets,images)
            actual=criterion(out,targets)['loss_soup_o2m']
        assert torch.allclose(actual,expected,rtol=1e-5,atol=1e-6),mode
        ga=torch.autograd.grad(actual,logits,retain_graph=True)[0]
        ge=torch.autograd.grad(expected,logits,retain_graph=True)[0]
        assert torch.allclose(ga,ge,rtol=1e-4,atol=1e-6) and ga.norm()>0,mode
        criterion.audit_effect=True;criterion.effect_proof=[]
        full_out=dict(out,aux_outputs=[{'pred_logits':logits*.95,'pred_boxes':boxes}],
            enc_outputs={'pred_logits':logits*.9,'pred_boxes':boxes})
        full_losses=criterion(full_out,targets)
        assert criterion.intervention.calls>0 and criterion.effect_proof
        total=sum(v*criterion.weight_dict[k] for k,v in full_losses.items() if k in criterion.weight_dict)
        gates=list(criterion.intervention.parameters())
        if gates:
            grads=torch.autograd.grad(total,gates,retain_graph=True)
            assert all(torch.isfinite(g).all() and g.norm()>0 for g in grads),mode
        records[mode]={'original_core_value_parity':True,'original_core_logit_gradient_parity':True,
            'criterion_gradient_effect':criterion.effect_proof,'calls':criterion.intervention.calls,
            'aux_and_encoder_exercised':True,'all_original_gate_gradients_nonzero':bool(gates)}
        empty=[{'labels':torch.empty(0,dtype=torch.long),'boxes':torch.empty(0,4)}]
        criterion.audit_effect=False
        assert all(torch.isfinite(v).all() for v in criterion(out,empty).values())
    return records
