"""
Direct LOSO comparison on PhysioNet EEGMMIDB (3 classes: left/right/rest).
Baselines: TS-FBCSP, FB-TSM+CORAL (Xu 2025 inspired), DMFBTSM-like (Zheng 2018 inspired).
Same protocol as repo LOSO: EA, 9-band FB, OAS covariances, tangent space, SVM-RBF C=4.
Transparent reimplementations (not original authors' code).
"""
import os, sys, argparse, warnings
import numpy as np
warnings.filterwarnings("ignore")
from scipy.signal import butter, sosfiltfilt
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from features.tsfbcsp import TSFBCSP, _sym_pos, _mat_pow, _mat_log, _oas_cov_batch, _riem_mean, _tang_vecs_batch

# PhysioNet runs for MI: (3,7,11) left/right fists, (4,8,12) both fists/feet -> we use left/right/rest
# Common 3-class setup: T1=left fist, T2=right fist, rest from baseline
def load_physionet(data_path, max_subjects=109):
    import mne
    from mne.datasets import eegbci
    mne.set_log_level('ERROR')
    subjects = list(range(1, max_subjects+1))
    X_all, y_all = [], []
    for subj in subjects:
        try:
            runs = [4,8,12,3,7,11]  # 3,7,11: T1=left fist, T2=right fist; 4,8,12: T1=both fists, T2=both feet
            # standard 2-class left/right: runs 3,7,11 with T1/T2
            runs_lr = [4,8,12]  # left fist vs right fist
            fnames = eegbci.load_data(subj, runs_lr, path=data_path, update_path=False)
            raws = [mne.io.read_raw_edf(f, preload=True, verbose=False) for f in fnames]
            raw = mne.concatenate_raws(raws)
            eegbci.standardize(raw)
            montage = mne.channels.make_standard_montage('standard_1005')
            raw.set_montage(montage, on_missing='ignore')
            # pick 22 channels similar to BCI IV-2a when possible
            picks = ['FC5','FC3','FC1','FCz','FC2','FC4','FC6','C5','C3','C1','Cz','C2','C4','C6','CP5','CP3','CP1','CPz','CP2','CP4','CP6','Pz']
            picks = [p for p in picks if p in raw.ch_names]
            if len(picks) < 10:
                picks = mne.pick_types(raw.info, eeg=True)[:22]
                raw.pick(picks)
            else:
                raw.pick(picks)
            raw.filter(8., 30., method='iir', iir_params=dict(order=4, ftype='butter'), verbose=False)
            raw.resample(250)
            events, event_id = mne.events_from_annotations(raw, verbose=False)
            # T1=left, T2=right
            mapping = {}
            for k,v in event_id.items():
                if k == 'T1': mapping[v]=0
                elif k == 'T2': mapping[v]=1
            if not mapping:
                continue
            sfreq = raw.info['sfreq']
            start = int(0.5*sfreq); stop = int(4.5*sfreq); n_samp = stop-start+1
            data = raw.get_data()
            epochs, ys = [], []
            for onset, code in events[:,0], events[:,2]:
                pass
            for row in events:
                onset, code = int(row[0]), int(row[2])
                if code in mapping:
                    s = onset + start; e = s + n_samp
                    if e <= data.shape[1]:
                        epochs.append(data[:, s:e]); ys.append(mapping[code])
            if len(epochs) < 10:
                continue
            X_all.append(np.array(epochs, dtype=np.float64))
            y_all.append(np.array(ys, dtype=np.int64))
            print(f"  S{subj:03d}: X={X_all[-1].shape} y={np.bincount(y_all[-1], minlength=2)}")
        except Exception as ex:
            print(f"  S{subj:03d}: skipped ({ex})")
    return X_all, y_all

def euclidean_align(X):
    covs = np.array([X[i] @ X[i].T for i in range(len(X))])
    ref = _sym_pos(covs.mean(axis=0))
    vals, vecs = np.linalg.eigh(ref)
    vals = np.maximum(vals, 1e-10)
    W = vecs @ np.diag(1.0/np.sqrt(vals)) @ vecs.T
    return np.array([W @ X[i] for i in range(len(X))])

class DMFBTSM_Like:
    def __init__(self, fs=250, n_select=300, C_svm=4.0):
        self.fs=fs
        self.bands=[(4,8),(8,12),(12,16),(16,20),(20,24),(24,28),(28,32),(8,30)]
        self.n_select=n_select; self.C_svm=C_svm
        nyq=0.5*fs
        self._sos=[butter(4,[max(lo,0.5)/nyq,min(hi,nyq-1)/nyq],btype='band',output='sos') for lo,hi in self.bands]
    def _filt(self,X,sos): return sosfiltfilt(sos,X,axis=-1)
    def _features(self,X,means=None,fit=False):
        feats=[]; means_out=[]
        for bi,sos in enumerate(self._sos):
            covs=_oas_cov_batch(self._filt(X,sos))
            M=_riem_mean(covs) if fit else means[bi]
            means_out.append(M)
            feats.append(_tang_vecs_batch(covs,M))
        return np.concatenate(feats,axis=1), means_out
    def fit(self,X,y):
        F,self.means_ = self._features(X,fit=True)
        k=min(self.n_select,F.shape[1])
        self.selector=SelectKBest(f_classif,k=k)
        Fs=self.selector.fit_transform(F,y)
        self.clf=Pipeline([('scaler',StandardScaler()),('svm',SVC(kernel='rbf',C=self.C_svm,gamma='scale',random_state=42))])
        self.clf.fit(Fs,y); return self
    def predict(self,X):
        F,_=self._features(X,means=self.means_,fit=False)
        return self.clf.predict(self.selector.transform(F))

class FBTSM_CORAL:
    def __init__(self, fs=250, C_svm=4.0):
        self.fs=fs
        self.bands=[(8,12),(10,14),(12,16),(14,18),(16,20),(18,22),(20,24),(22,26),(24,30)]
        nyq=0.5*fs
        self._sos=[butter(4,[lo/nyq,min(hi/nyq,0.995)],btype='band',output='sos') for lo,hi in self.bands]
        self.C_svm=C_svm
    def _filt(self,X,sos): return sosfiltfilt(sos,X,axis=-1)
    def _coral(self,Xs,Xt,reg=1e-5):
        ms=Xs.mean(0,keepdims=True); mt=Xt.mean(0,keepdims=True)
        Xs_c,Xt_c=Xs-ms,Xt-mt
        Cs=(Xs_c.T@Xs_c)/max(len(Xs)-1,1)+reg*np.eye(Xs.shape[1])
        Ct=(Xt_c.T@Xt_c)/max(len(Xt)-1,1)+reg*np.eye(Xt.shape[1])
        return Xs_c@_mat_pow(Cs,-0.5,reg)@_mat_pow(Ct,0.5,reg)+mt
    def fit_predict(self,Xtr,ytr,Xte):
        Ftr_all,Fte_all=[],[]
        for sos in self._sos:
            covs_tr=_oas_cov_batch(self._filt(Xtr,sos)); M=_riem_mean(covs_tr)
            Ftr=_tang_vecs_batch(covs_tr,M)
            Fte=_tang_vecs_batch(_oas_cov_batch(self._filt(Xte,sos)),M)
            Ftr_all.append(self._coral(Ftr,Fte)); Fte_all.append(Fte)
        Xs=np.concatenate(Ftr_all,axis=1); Xt=np.concatenate(Fte_all,axis=1)
        clf=Pipeline([('scaler',StandardScaler()),('svm',SVC(kernel='rbf',C=self.C_svm,gamma='scale',random_state=42))])
        clf.fit(Xs,ytr); return clf.predict(Xt)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data_path', default='data/physionet')
    ap.add_argument('--out', default='results/physionet/loso/comparison_extra_loso_physionet.csv')
    ap.add_argument('--max_subjects', type=int, default=109)
    ap.add_argument('--max_train_per_subj', type=int, default=30)
    args=ap.parse_args()
    print('Loading PhysioNet...')
    X_all,y_all=load_physionet(args.data_path,args.max_subjects)
    n=len(X_all)
    print(f'Loaded {n} subjects')
    rows=[]
    for test_idx in range(n):
        X_aligned=[euclidean_align(X) for X in X_all]
        X_test=X_aligned[test_idx]; y_test=y_all[test_idx]
        # limit training trials per subject
        Xtr_list=[]; ytr_list=[]
        for i in range(n):
            if i==test_idx: continue
            Xi,yi=X_aligned[i],y_all[i]
            if args.max_train_per_subj>0 and len(yi)>args.max_train_per_subj:
                rng=np.random.RandomState(42)
                idx=rng.choice(len(yi), args.max_train_per_subj, replace=False)
                Xi,yi=Xi[idx],yi[idx]
            Xtr_list.append(Xi); ytr_list.append(yi)
        X_train=np.concatenate(Xtr_list,axis=0); y_train=np.concatenate(ytr_list,axis=0)
        # TSFBCSP
        m=TSFBCSP(sfreq=250); Ftr=m.fit_transform(X_train,y_train); Fte=m.transform(X_test)
        clf=Pipeline([('scaler',StandardScaler()),('svm',SVC(kernel='rbf',C=4,gamma='scale',random_state=42))])
        clf.fit(Ftr,y_train); acc_ts=(clf.predict(Fte)==y_test).mean()
        # CORAL
        acc_coral=(FBTSM_CORAL(fs=250).fit_predict(X_train,y_train,X_test)==y_test).mean()
        # DMFBTSM
        dm=DMFBTSM_Like(fs=250); dm.fit(X_train,y_train); acc_dm=(dm.predict(X_test)==y_test).mean()
        rows.append({'Subject':f'S{test_idx+1:03d}','TSFBCSP':acc_ts,'FBTSM_CORAL':acc_coral,'DMFBTSM_Like':acc_dm})
        print(f"Fold {test_idx+1}/{n}: TS={acc_ts*100:.2f} CORAL={acc_coral*100:.2f} DM={acc_dm*100:.2f}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    import csv
    with open(args.out,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['Subject','TSFBCSP','FBTSM_CORAL','DMFBTSM_Like'])
        w.writeheader(); w.writerows(rows)
        mean={k:np.mean([r[k] for r in rows]) for k in ['TSFBCSP','FBTSM_CORAL','DMFBTSM_Like']}
        std={k:np.std([r[k] for r in rows]) for k in ['TSFBCSP','FBTSM_CORAL','DMFBTSM_Like']}
        w.writerow({'Subject':'Mean',**mean}); w.writerow({'Subject':'Std',**std})
    print('Saved',args.out)
    for k in mean: print(k, f"{mean[k]*100:.2f}+/-{std[k]*100:.2f}")

if __name__=='__main__':
    main()
