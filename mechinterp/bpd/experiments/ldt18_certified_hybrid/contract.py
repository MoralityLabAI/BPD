"""Fail-closed versioned routing interface. A version is an external semantic contract."""
from dataclasses import dataclass
from hashlib import sha256
import json
import numpy as np
from router import Router


@dataclass(frozen=True)
class Answer:
    status: str
    value: int | None
    version: str
    registry_sha256: str
    confidence: float | None = None


class Registry:
    def __init__(self, version, allowed, outputs, start):
        if not isinstance(version, str) or not version.strip():
            raise ValueError('nonempty version required')
        allowed = np.array(allowed, dtype=np.int64, copy=True)
        outputs = tuple(map(int, outputs))
        if allowed.ndim != 2 or not 1 <= len(outputs) <= 12 or allowed.shape[0] != len(outputs):
            raise ValueError('unsupported registry shape (1..12 states)')
        if not all(v in (0,1) for v in outputs) or not 0 <= start < len(outputs):
            raise ValueError('invalid start or output')
        self._router = Router(allowed,outputs,start)
        self._version = version
        self._hash = sha256(json.dumps(dict(version=version,allowed=allowed.tolist(),outputs=outputs,start=start),sort_keys=True,separators=(',',':')).encode()).hexdigest()
        for a in (self._router.allowed,self._router.lut,self._router.out):a.flags.writeable=False

    def route(self, words, semantic_version, fallback=None, threshold=.9):
        """Fallback takes unresolved registered words; returns labels and confidence.

        The caller must independently establish that semantic_version applies.
        A registry digest identifies this content, not the external world semantics.
        Unregistered symbols and stale versions are quarantined without neural calls.
        """
        if not 0 <= threshold <= 1:raise ValueError('invalid threshold')
        out=[None]*len(words)
        def answer(status,value=None,confidence=None):return Answer(status,value,self._version,self._hash,confidence)
        if semantic_version != self._version:return [answer('version_mismatch') for _ in words]
        groups={}
        for i,w in enumerate(words):
            if any(not isinstance(a,(int,np.integer)) or not 0 <= a < self._router.allowed.shape[1] for a in w):
                out[i]=answer('unregistered_symbol');continue
            groups.setdefault(len(w),[]).append(i)
        for size,ix in groups.items():
            x=np.array([words[i] for i in ix],dtype=np.int64).reshape(len(ix),size)
            p=self._router.route(x);uncertain=np.flatnonzero(p<0)
            for i,v in zip(ix,p):
                if v>=0:out[i]=answer('certified',int(v))
            if not len(uncertain):continue
            if fallback is None:
                for j in uncertain:out[ix[j]]=answer('abstained')
                continue
            values,conf=map(np.asarray,fallback(x[uncertain]))
            if values.shape!=(len(uncertain),) or conf.shape!=values.shape or not np.isin(values,[0,1]).all() or not np.isfinite(conf).all() or not ((conf>=.5)&(conf<=1)).all():
                raise ValueError('malformed neural fallback')
            for j,v,c in zip(uncertain,values,conf):
                out[ix[j]]=answer('neural',int(v),float(c)) if c>=threshold else answer('abstained',confidence=float(c))
        return out
