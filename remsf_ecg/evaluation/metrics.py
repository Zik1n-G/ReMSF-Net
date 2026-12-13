"""Prospective metrics and disjoint post-hoc diagnostics for frozen predictions."""
from collections import defaultdict
from dataclasses import dataclass
import math

import numpy as np
from scipy.special import expit, logsumexp


@dataclass
class Cohort:
    name: str
    labels: np.ndarray
    records: np.ndarray
    clusters: np.ndarray
    physical: np.ndarray
    strata: dict


def codes(values):
    return np.unique(values,return_inverse=True)[1]


def rows_to_cohort(name, rows):
    record = []
    cluster = []
    labels = []
    strata = defaultdict(list)
    gates = []
    for i,r in enumerate(rows):
        key = r.get("record_id") or r.get("ecg_id") or r.get("record") or (str(i) if name=="cachet_cadb" else None)
        if not key: raise ValueError("Missing record identifier")
        record.append(key)
        cluster.append(r.get("patient_id") or r.get("subject_id") or r.get("group") or key)
        for col in ("gate",):
            if str(r[col]) not in ("0","1"):
                raise ValueError("Invalid physical gate flag")
        gates.append(int(r["gate"]))
        label = r.get("label_3way","UNKNOWN")
        tag = r.get("window_class")
        if name in ("Tune","Select","Verify"):
            label = r["label"]
            if label=="~":
                strata["native:U"].append(i)
        elif name=="cachet_cadb":
            label = {"AF":"A","NSR":"N","Other":"O","Noise":"~"}[r["label"]]
            strata["class:"+r["label"]].append(i)
        elif name=="iridia_af":
            label = {"AF":"A","NON_AF":"B"}[r["label"]]
        elif name=="ltafdb":
            label = {"AF_PURE":"A","AF_MAJOR":"A","NSR_PURE":"N",
                     "OTHER_RHYTHM":"O","AFL":"O"}.get(tag,"UNKNOWN")
            strata["window_class:"+tag].append(i)
        elif name=="butqdb":
            for kind in ("dominant_class","worst_class"):
                strata[kind+":"+r[kind]].append(i)
            if r["is_pure_class"]=="1":
                strata["pure_class:"+r["dominant_class"]].append(i)
        elif name=="tele_ecg":
            strata["quality_tier:"+r["quality_tier"]].append(i)
        for subgroup in r.get("o_subgroups","").split(";"):
            if label=="O" and subgroup:
                strata["o_subgroup:"+subgroup].append(i)
        if name=="ptbxl_allrhythm":
            strata["noise_flag:"+r.get("has_noise_flag","unknown")].append(i)
        if label not in {"A","N","O","B","~","UNKNOWN"}:
            raise ValueError("Unexpected frozen rhythm label")
        labels.append(label)
    for i,r in enumerate(rows):
        if "win_idx" in r and int(r["win_idx"])!=i:
            raise ValueError("Frozen manifest and wave order disagree")
    return Cohort(name,np.asarray(labels),codes(record),codes(cluster),np.asarray(gates,dtype=bool),strata)


def scores(logits,shift):
    rhy = logits[:,:3]
    raw = rhy[:,0]-logsumexp(rhy[:,1:],axis=1)
    shifted = rhy+shift
    return raw,shifted[:,0]-logsumexp(shifted[:,1:],axis=1),logits[:,3]-logsumexp(rhy,axis=1)


def decide(gate, quality, alarm, threshold):
    q,a = threshold["quality"],threshold["alert"]
    keep = gate.copy() if q is None else gate & (quality<q)
    return keep,keep.copy() if a is None else keep & (alarm>=a)


def div(a,b):
    return float(a/b) if b else None


class Rank:
    """Exact weighted AP/AUC with grouped score ties, reusable in cluster bootstrap."""
    def __init__(self, labels, score, clusters):
        order = np.argsort(score,kind="stable")
        self.y = labels[order]
        self.group = clusters[order]
        self.ends = np.r_[np.flatnonzero(np.diff(score[order]))+1,len(order)] if len(order) else np.array([],int)

    def __call__(self, weights):
        if not len(self.ends):
            return None,None
        w = weights[self.group]
        p,n = np.cumsum(w*self.y),np.cumsum(w*~self.y)
        pt,nt = p[-1],n[-1]
        if not pt or not nt:
            return None,None
        p,n = p[self.ends-1],n[self.ends-1]
        dp,dn = np.diff(p,prepend=0),np.diff(n,prepend=0)
        d = pt+nt-p-n+dp+dn
        prec = np.divide(pt-p+dp,d,out=np.zeros(len(d)),where=d>0)
        ap = np.sum(dp*prec)/pt
        auc = np.sum(dp*(n-.5*dn))/(pt*nt)
        return float(ap),float(auc)


class Evaluation:
    def __init__(self, cohort, arrays):
        self.cohort = cohort
        self.arrays = {k:arrays[k] for k in ("keep","alert","alarm")}
        lab = cohort.labels
        self.af = lab=="A"
        self.neg = np.isin(lab,("N","O","B"))
        use = self.af|self.neg
        self.nclusters = int(cohort.clusters.max())+1
        self.ones = np.ones(self.nclusters,dtype=np.int64)
        self.window = Rank(self.af[use],arrays["raw"][use],cohort.clusters[use])
        self.record = None
        if cohort.name!="cachet_cadb" and use.any():
            ids = cohort.records[use]
            cnt = np.bincount(ids)
            good = cnt>0
            p = np.bincount(ids,weights=arrays["raw"][use],minlength=len(cnt))[good]/cnt[good]
            y = np.bincount(ids,weights=self.af[use],minlength=len(cnt))[good]>0
            cluster_by_record = np.full(len(cnt),-1)
            cluster_by_record[ids] = cohort.clusters[use]
            if not np.array_equal(cluster_by_record[ids],cohort.clusters[use]):
                raise ValueError("Record crosses patient/duplicate groups")
            self.record = Rank(y,p,cluster_by_record[good])
        keep, alert = arrays["keep"],arrays["alert"]
        masks = {"af":self.af,"n":lab=="N","o":lab=="O","neg":self.neg,"u":lab=="~",
                 "unknown":lab=="UNKNOWN","keep":keep,"total":np.ones(len(lab),bool),
                 "u_rejected":(lab=="~")&~keep,"af_kept":self.af&keep,"neg_kept":self.neg&keep,
                 "af_alert":self.af&alert,"n_alert":(lab=="N")&alert,"o_alert":(lab=="O")&alert,
                 "fp":self.neg&alert,"tn":self.neg&keep&~alert}
        self.keys = list(masks)
        self.counts = np.stack([np.bincount(cohort.clusters[v],minlength=self.nclusters) for v in masks.values()])
        noise = lab=="~"
        self.u_counts = np.zeros((2,self.nclusters),int)
        if noise.any() and cohort.name in ("Tune","Verify","Select"):
            for r in np.unique(cohort.records[noise]):
                idx = np.flatnonzero(cohort.records==r)
                g = cohort.clusters[idx[0]]
                self.u_counts[:,g] += (1,int(not keep[idx].any()))
        self.calibration = [self.bin_sums(arrays[key],use&keep) for key in ("raw","calibrated")]

    def bin_sums(self, score, mask):
        prob = expit(score[mask])
        bins = np.minimum((prob*15).astype(int),14)
        ix = self.cohort.clusters[mask]*15+bins
        res = [np.bincount(ix,weights=w,minlength=self.nclusters*15).reshape(-1,15)
               for w in (None,prob,self.af[mask])]
        return np.asarray(res)

    def metric(self, weights=None):
        w = self.ones if weights is None else weights
        n = dict(zip(self.keys,self.counts@w))
        u, ur = self.u_counts@w
        window_ap,window_auc = self.window(w)
        rec_ap,rec_auc = self.record(w) if self.record else (None,None)
        ece = []
        for counts in self.calibration:
            sizes,prob,y = counts.transpose(0,2,1)@w
            ece.append(div(np.abs(prob-y).sum(),sizes.sum()))
        tp,fp,tn = n["af_alert"],n["fp"],n["tn"]
        ppv = div(tp,tp+fp)
        return {"record_ap":rec_ap,"record_auroc":rec_auc,"window_ap":window_ap,"window_auroc":window_auc,
                "af_retention":div(n["af_kept"],n["af"]),"af_joint_detection":div(tp,n["af"]),
                "accepted_sens":div(tp,n["af_kept"]),"accepted_spec":div(tn,n["neg_kept"]),"accepted_ppv":ppv,
                "accepted_f1":div(2*tp,n["af_kept"]+tp+fp),"full_sens":div(tp,n["af"]),"full_spec":div(tn,n["neg"]),
                "full_ppv":ppv,"full_f1":div(2*tp,n["af"]+tp+fp),
                "o_fpr":div(n["o_alert"],n["o"]),"n_fpr":div(n["n_alert"],n["n"]),
                "ece_raw":ece[0],"ece_calibrated":ece[1],"u_record_reject":div(ur,u),
                "coverage":div(n["keep"],n["total"]),"u_window_reject":div(n["u_rejected"],n["u"])}


def subgroup(evaluation):
    for stratum, ids in evaluation.cohort.strata.items():
        if stratum.startswith(("o_subgroup:","window_class:")):
            keep = evaluation.arrays["keep"][ids]
            alert = evaluation.arrays["alert"][ids]
            yield {"stratum":stratum,"n":len(ids),"retained":int(keep.sum()),"alerted":int(alert.sum()),
                   "full_alert_rate":div(alert.sum(),len(ids))}


def bootstrap(left, right=None, repetitions=2000, seed=2026112501):
    from copy import copy
    def aggregate(group):
        result=copy(group[0])
        if any(ev.cohort is not result.cohort for ev in group):
            raise ValueError("Seed rows are not aligned")
        def metric(weights=None):
            rows=[ev.metric(weights) for ev in group]
            return {k:float(np.mean([row[k] for row in rows])) if all(row[k] is not None for row in rows) else None for k in rows[0]}
        result.metric=metric
        return result
    if right and len(left)!=len(right): raise ValueError("Unpaired seeds")
    left=aggregate(left)
    right=aggregate(right) if right else None
    if right is not None and right.cohort is not left.cohort:
        raise ValueError("Paired resampling requires a common cohort alignment")
    cohort = left.cohort
    if cohort.name=="cachet_cadb":
        return []
    masks = (left.af,left.neg,cohort.labels=="~")
    stratum = np.zeros(left.nclusters,dtype=np.int64)
    for i,mask in enumerate(masks):
        stratum[np.unique(cohort.clusters[mask])] |= 1<<i
    if cohort.name in ("butqdb","tele_ecg"):
        primary = "worst_class:" if cohort.name=="butqdb" else "quality_tier:"
        tags = (v for k,v in sorted(cohort.strata.items()) if k.startswith(primary))
        for i,idx in enumerate(tags):
            stratum[np.unique(cohort.clusters[idx])] |= 1<<i
    keys = [np.flatnonzero(stratum==c) for c in np.unique(stratum)]
    observed = left.metric()
    other = right.metric() if right else {}
    estimands = [k for k,v in observed.items() if v is not None and (right is None or other[k] is not None)]
    if not estimands:
        return []
    samples = {k:[] for k in estimands}
    rng = np.random.default_rng(seed)
    for _ in range(repetitions):
        weights = np.bincount(np.concatenate([rng.choice(v,len(v),replace=True) for v in keys]),
                              minlength=left.nclusters)
        a,b = left.metric(weights),(right.metric(weights) if right else {})
        for k in estimands:
            if a[k] is not None and (not right or b[k] is not None):
                samples[k].append(a[k] - (b[k] if right else 0))
    return [{"metric":k,"estimate":observed[k]-(other[k] if right else 0),
             "ci_low":float(np.quantile(v,.025)) if v else None,
             "ci_high":float(np.quantile(v,.975)) if v else None,
             "B":repetitions,"valid_B":len(v),"clusters":left.nclusters}
            for k,v in samples.items()]

def prior_shift(labels):
    priors = np.array([(labels == k).sum() for k in ("A", "N", "O")], dtype=float)
    reference = np.array([0.50, 0.25, 0.25])
    if np.any(priors<=0): raise ValueError("Tune needs A, N and O")
    return np.log(priors / priors.sum() / reference)
def select_threshold(labels, quality, alarm, gate, u_records, learned):
    af = labels == "A"
    target = math.ceil(0.95 * af.sum())
    finite = quality[np.isfinite(quality)]
    candidates = np.unique(finite).tolist() + [None] if learned else [None]
    best_key, chosen, selected = None, None, gate
    for threshold in candidates:
        accepted = gate if threshold is None else gate & (quality < threshold)
        n_af = int((accepted & af).sum())
        if n_af < target:
            continue
        rejected = sum(not accepted[index].any() for index in u_records)
        key = (rejected, n_af, np.inf if threshold is None else threshold)
        if best_key is None or key > best_key:
            best_key, chosen, selected = key, threshold, accepted
    need = math.ceil(0.90 * af.sum())
    passing = np.sort(alarm[selected & af])[::-1]
    tau = float(passing[need - 1]) if need and len(passing) >= need else None
    return {"quality": chosen, "alert": tau, "af_retention_target_reachable": best_key is not None,
            "af_joint_target_reachable": tau is not None}
def posterior(logits, point):
    return scores(logits.astype(np.float64), np.asarray(point["prior_shift"]))


def threshold(c, y):
    if c.name!="Tune" or "~" not in c.labels: raise ValueError("Tune must include real noise")
    shift = prior_shift(c.labels)
    _, alarm, quality = scores(y.astype(np.float64), shift)
    noise = [np.flatnonzero(c.records == key) for key in np.unique(c.records[c.labels == "~"])]
    return {"source": "Tune", "prior_shift": shift.tolist(),
            "threshold": select_threshold(c.labels, quality, alarm, c.physical, noise, True)}
