import faulthandler,signal; faulthandler.register(signal.SIGUSR1,all_threads=True)
"""Executa o fluxo INTERATIVO da GUI do BIURI em modo offscreen (sem alterar o código do BIURI): carrega ARFF (+OWL), treina, compara métricas e imprime o que a aplicação mostra."""
import os, sys, time, json, re
os.environ["QT_QPA_PLATFORM"]="offscreen"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from PyQt6.QtWidgets import QApplication, QMessageBox
msgs=[]
for n in ("warning","information","critical","question"):
    setattr(QMessageBox,n,staticmethod(lambda *a,_n=n,**k:(msgs.append((_n,str(a[1:3]))),QMessageBox.StandardButton.Ok)[1]))
QMessageBox.exec=lambda self,*a:(print("ERRBOX",self.text(),"|",self.informativeText(),"|",self.detailedText()[-1500:],flush=True),0)[1]

import numpy as _np
import core.trepan_reloaded_extractor as _E, core.trepan_reloaded_historical as _H
CAP={"fits":[],"X_dev":None,"y_dev":None}
_ot=_E.tune_scientific_trepan
def _tw(X,y,*a,**k):
    CAP["X_dev"]=_np.array(X,dtype=float); CAP["y_dev"]=_np.array(y); return _ot(X,y,*a,**k)
_E.tune_scientific_trepan=_tw
import core.reloaded_lambda_stage as _LS
_ols=_LS.run_lambda_stage
def _lsw(X,y,*a,**k):
    CAP["X_dev"]=_np.array(X,dtype=float); CAP["y_dev"]=_np.array(y); return _ols(X,y,*a,**k)   # Fase 3b: o desenvolvimento do Reloaded entra no estágio Λ
_LS.run_lambda_stage=_lsw
_of=_H.TrepanReloadedClassifier.fit
def _fw(self,X,y=None,**kw):
    CAP["fits"].append({"n":len(X),"params":self.get_params(deep=False),"kw":dict(kw),"X":_np.array(X,dtype=float)})
    return _of(self,X,y,**kw)
_H.TrepanReloadedClassifier.fit=_fw
if os.environ.get("BIURI_V2_POLARITY")=="1":      # braço exploratório: porta de polaridade ligada na agregação de irmãos
    import core.ontology_processor as _OP
    _ofit=_OP.OntologyProcessor.fit
    def _pfit(self,*a,**k):
        self.polarity_gate=True; return _ofit(self,*a,**k)
    _OP.OntologyProcessor.fit=_pfit
# ---- Fase 3f v2.1: partilha EXATA do estágio estrutural (cego à ontologia) e modo «lean» (sem o estágio Λ duplicado do extrator da GUI) ----
import hashlib as _hl, pickle as _pk
STRUCT_LOG={"cache":"disabled"}
_SHARE=os.environ.get("BIURI_V2_SHARE_DIR","")
if _SHARE:
    import fcntl as _fc
    import core.trepan_scientific_tuning as _TS2
    _orig_tune2=_TS2.tune_scientific_trepan
    def _tune_cached(X,y,*a,**k):
        orc=k.get("oracle"); h=_hl.sha256()
        try:
            Xa=_np.ascontiguousarray(_np.asarray(X,dtype=float)); ya=_np.asarray(y)
            h.update(Xa.tobytes()); h.update(str(Xa.shape).encode()); h.update(_np.ascontiguousarray(ya).tobytes())
            for kk in sorted(k):
                if kk=="oracle": continue
                r=repr(k[kk])
                if " at 0x" in r: raise ValueError("kwarg não determinístico: "+kk)
                h.update(kk.encode()+r.encode())
            h.update(_np.ascontiguousarray(_np.asarray(orc.predict(Xa))).tobytes())
            if hasattr(orc,"predict_proba"): h.update(_np.ascontiguousarray(_np.asarray(orc.predict_proba(Xa),dtype=float)).tobytes())     # chave matemática exata: o professor é o mesmo
        except Exception as e:
            STRUCT_LOG["cache"]="skipped: "+repr(e)[:80]; return _orig_tune2(X,y,*a,**k)
        key=h.hexdigest()[:24]; os.makedirs(_SHARE,exist_ok=True); path=os.path.join(_SHARE,f"struct_{key}.pkl")
        with open(os.path.join(_SHARE,f"struct_{key}.lock"),"w") as lk:
            _fc.flock(lk,_fc.LOCK_EX)
            if os.path.exists(path):
                STRUCT_LOG["cache"]="hit"; STRUCT_LOG["key"]=key; return _pk.load(open(path,"rb"))
            t0=time.time(); out=_orig_tune2(X,y,*a,**k); STRUCT_LOG.update(cache="miss",key=key,seconds=round(time.time()-t0,1))
            _pk.dump(out,open(path+".tmp","wb")); os.replace(path+".tmp",path); return out
    _TS2.tune_scientific_trepan=_tune_cached
if os.environ.get("BIURI_V2_LEAN")=="1":
    # O estágio Λ do extrator da GUI repetiria exatamente o de ``evaluate_unit`` (mesmas entradas): no modo lean o extrator recebe um resultado trivial (Original equivalente, λ=0)
    # e o protocolo corre o estágio UMA vez. O R do GUI deixa de ser o R do protocolo (que é o que se avalia).
    import core.reloaded_lambda_stage as _LS2
    import core.reloaded_v2_protocol as _PROTO        # liga o protocolo ao estágio REAL antes de o extrator receber o stub
    assert _PROTO.run_lambda_stage is not None
    from core.reloaded_selector import SelectionResult as _SR, STATUS_MIRRORED as _SM
    _real_stage=_LS2.run_lambda_stage
    def _stub_stage(X,y,*a,**k):
        CAP["X_dev"]=_np.array(X,dtype=float); CAP["y_dev"]=_np.array(y)
        sel=_SR(status=_SM,chosen="original",chosen_params={"semantic_lambda":0.0,"semantic_calibration":None},rows=[],reference_original={"accuracy":0.0,"fidelity":0.0},
                n_selection_rows=0,pareto_front=["original"],reasons=["lean_gui_stub"],config_fingerprint="lean")
        return _LS2.LambdaStageResult(selection=sel,accounting={"cache_enabled":False,"lean_stub":True,"physical_rows":0},folds=[])
    _LS2.run_lambda_stage=_stub_stage
app=QApplication([])
from gui.biuri_app_complete import BiuriApp
arff, owl, out = sys.argv[1], (sys.argv[2] if sys.argv[2]!="-" else None), sys.argv[3]
w=BiuriApp(); w.show()
texts=[]; _o=w.show_results
w.show_results=lambda t,*a,**k:(texts.append(str(t)),_o(t,*a,**k))[1]
_f=w._on_training_finished; w._on_training_finished=lambda r,d:(print('FINISHED',{k:(str(v)[:600]) for k,v in r.items()},flush=True),_f(r,d))[1]
_g=w._on_training_failed; w._on_training_failed=lambda e,d:(print('FAILED',str(e)[:1500],flush=True),_g(e,d))[1]
w.load_data_from_file(arff)
if owl: print("ontologia carregada:", w.load_ontology_from_file(owl))
print("ESQUEMA",w.arff_meta.get("target"),w.arff_meta.get("classes"),flush=True); w.train_model(); print("MSGS",msgs,flush=True)
t0=time.time()
import threading
while time.time()-t0<(600 if w.mlp_model is None and getattr(w,"_training_worker",None) is None else int(os.environ.get("BIURI_V2_TRAIN_TIMEOUT","28800"))):
    app.processEvents(); time.sleep(0.05)
    wk=getattr(w,"_training_worker",None)
    if int(time.time()-t0)%20==0 and not globals().get('_l')==int(time.time()): globals()['_l']=int(time.time()); print('TXT',texts[-3:],flush=True); print('ST',time.time()-t0,wk,wk and wk.isRunning(),w.mlp_model is not None,[t.name for t in threading.enumerate()],flush=True)
    if wk is not None and not wk.isRunning() and getattr(w,"mlp_model",None) is not None: break
for _ in range(60): app.processEvents(); time.sleep(0.05)
dur=time.time()-t0
try:
    w.compare_metrics()
except Exception as e: print("compare ERR",repr(e)[:300],flush=True)
t1=time.time()
def _md():
    mw=getattr(w,"metrics_widget",None); v=getattr(mw,"metrics_visualizer",None); return getattr(v,"models_data",{}) if v else {}
while time.time()-t1<int(os.environ.get("BIURI_V2_METRICS_TIMEOUT","7200")):
    app.processEvents(); time.sleep(0.1)
    if len(_md())>=4: 
        for _ in range(30): app.processEvents(); time.sleep(0.1)
        break

SEL=None
try:
    from core.reloaded_lambda_stage import LambdaStageConfig
    from core.reloaded_v2_protocol import evaluate_unit
    from core.trepan_original import TrepanOriginalClassifier
    from core.c45_j48_tree import C45Classifier
    nd=len(CAP["X_dev"]) if CAP["X_dev"] is not None else -1
    cand=[f for f in CAP["fits"] if f["n"]==nd]
    if not cand: raise RuntimeError("fit final do Reloaded não capturado")
    cap=cand[-1]; kw=dict(cap["kw"]); oracle=kw.pop("oracle"); names=kw.pop("feature_names")
    from core.oracle_cache import CachedOracle
    if isinstance(oracle,CachedOracle): oracle=oracle._inner      # Fase 3b/3c: o ajuste final do Reloaded (λ>0) usa o oráculo envolvido na cache; o protocolo usa o oráculo de base
    base_keys=set(TrepanOriginalClassifier().get_params())
    base={k:v for k,v in cap["params"].items() if k in base_keys}; base.update(json.loads(os.environ.get("BIURI_V2_FACTORS","{}")))   # Fase 3d: factores comuns (sampler, beam_width) iguais para O_T e R
    rparams={k:v for k,v in cap["params"].items() if k not in base_keys}
    from sklearn.base import clone
    from core.hybrid_oracle import FeatureProjectedOracle
    # Fase 3f: braço de professor (T_MLP / T_H / T_E); '' mantém o professor capturado (comportamento anterior)
    TEACHER=os.environ.get("BIURI_V2_TEACHER",""); TEACHER_INFO={"arm":TEACHER or "captured"}
    if TEACHER:
        from core.trepan_reloaded_extractor import _AlignedOracleView as _AV
        _ext=w.trepan.extractor
        if TEACHER=="MLP":
            oracle=_AV(_ext,w.mlp_model,names); TEACHER_INFO["oracle_type"]="MLP"
        elif TEACHER=="E":
            _b=getattr(_ext,"nested_teacher_builder",None)
            if _b is None: raise RuntimeError("T_E: construtor aninhado ausente (o treino híbrido não correu).")
            oracle=_AV(_ext,_b.ensemble(cap["X"],CAP["y_dev"]),names); TEACHER_INFO["oracle_type"]="T_E"; TEACHER_INFO["audit"]=_b.last_audit_
        elif TEACHER=="H":
            if type(getattr(oracle,"oracle",oracle)).__name__=="WeightedHybridOracle": TEACHER_INFO["oracle_type"]="T_H"
            else:
                TEACHER_INFO["oracle_type"]="T_H_REJECTED_USES_MLP"; oracle=_AV(_ext,w.mlp_model,names)

    from core.trepan_reloaded_extractor import _AlignedOracleView
    factory=None
    if TEACHER=='E':
        from core.trepan_reloaded_extractor import nested_oracle_factory as _nof
        factory=_nof(oracle,teacher_arm='T_E')
    elif isinstance(oracle,_AlignedOracleView) and type(getattr(oracle,'oracle',None)).__name__=='WeightedHybridOracle':
        from core.trepan_reloaded_extractor import nested_oracle_factory as _nof
        factory=_nof(oracle)
    elif isinstance(oracle,_AlignedOracleView):
        def factory(Xf,yf):
            Zf=oracle._matrix(Xf); m=clone(oracle.oracle); m.fit(Zf,yf)
            return _AlignedOracleView(oracle.extractor,m,oracle.feature_names)
    elif isinstance(oracle,FeatureProjectedOracle):
        idx=list(oracle.original_indices); mdl=oracle.model; nfe=oracle.n_features_in_
        def factory(Xf,yf):
            m=clone(mdl); m.fit(Xf[:,idx],yf); return FeatureProjectedOracle(m,idx,nfe)
    ctx=getattr(w,"_trepan_reloaded_context",None); so=w._eval_split_original
    Xte_enr=_np.asarray(ctx["X_test"],dtype=float); yte=_np.asarray(so["y_test"])
    Xtr_o=_np.asarray(so["X_train"],dtype=float); ytr_o=_np.asarray(so["y_train"]); Xte_o=_np.asarray(so["X_test"],dtype=float)
    assert len(Xte_enr)==len(yte)==len(Xte_o), (len(Xte_enr),len(yte),len(Xte_o))
    y_teacher=_np.asarray(oracle.predict(Xte_enr)); y_mlp=_np.asarray(w.mlp_model.predict(Xte_o))
    c45=C45Classifier().fit(Xtr_o,ytr_o)
    hist=w.trepan_original_tree
    t1=time.time()
    open(os.path.join(os.path.dirname(os.path.abspath(out)),'STAGE_START'),'w').write(str(time.time()))      # marcador: início do protocolo (estágio Λ) para monitorização
    SEL=evaluate_unit(X_dev=cap["X"],y_dev=CAP["y_dev"],X_test=Xte_enr,y_test=yte,oracle_final=oracle,y_oracle_test_teacher=y_teacher,y_oracle_test_frozen_mlp=y_mlp,
        oracle_factory=factory,feature_names=names,base_params=base,reloaded_params=rparams,reloaded_fit_kwargs=kw,config=LambdaStageConfig(**({'m_seeds':int(os.environ['BIURI_V2_M_SEEDS'])} if os.environ.get('BIURI_V2_M_SEEDS') else {})),
        c45_test_predict=lambda: c45.predict(Xte_o),
        historical_original_test_predict=lambda: _np.asarray(hist.predict(Xte_o)),
        dev_ids=so.get('train_indices'),test_ids=so.get('test_indices'),
        n_bootstrap=1000,random_state=42)
    SEL["teacher"]=TEACHER_INFO; SEL["struct_cache"]=STRUCT_LOG; SEL["lean_gui"]=os.environ.get("BIURI_V2_LEAN")=="1"; SEL["oracle_type"]=type(oracle).__name__; SEL["seconds"]=round(time.time()-t1,1); SEL["dev_rows"]=nd; SEL["final_oracle_label_agreement_on_dev"]=float(_np.mean(_np.asarray(oracle.predict(cap["X"]))==CAP["y_dev"]))
    print("UNIT",SEL["selection"]["status"],SEL["selection"]["chosen"],SEL["rows"],flush=True)
except Exception as e:
    import traceback; SEL={"error":repr(e),"trace":traceback.format_exc()[-2500:]}; print("UNIT_ERRO",repr(e),SEL["trace"],flush=True)
md=getattr(getattr(w,"metrics_widget",None),"metrics_visualizer",None)
models=getattr(md,"models_data",{}) if md else {}
full="\n".join(texts)
res={"arff":arff,"owl":owl,"train_seconds":round(dur,1),"mlp_trained":w.mlp_model is not None,"models":{k:{kk:vv for kk,vv in v.items() if isinstance(vv,(int,float,str,type(None)))} for k,v in models.items()},"messages":msgs[:8],"text":full}
res["selector"]=SEL
try:
    res["extractor_lambda_stage"]=(getattr(w.trepan.extractor,"_last_canonical_info",{}) or {}).get("scientific_semantic_tuning")
except Exception as e: res["extractor_lambda_stage"]={"error":repr(e)}
json.dump(res,open(out,"w"),ensure_ascii=False,indent=1,default=str)
print("fim", round(dur,1), "modelos:", list(models))
w.close()
