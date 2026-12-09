"""Bind claimed architecture families to pinned local evidence and tensor schemas."""
import json,re
from pathlib import Path
from urllib.parse import urlsplit
from research.bpd_foundations.theta01.probe import sha_stream

def _evidence_path(root,relative):
    if not isinstance(relative,str):raise ValueError('invalid evidence path')
    p=Path(relative)
    if p.is_absolute() or not p.parts or '..' in p.parts:raise ValueError('unsafe evidence path')
    result=(root/p).resolve()
    if not result.is_relative_to(root.resolve()) or not result.is_file():raise ValueError('missing or escaping evidence')
    return result

def _pinned_url(url,revision):
    if not isinstance(url,str) or not isinstance(revision,str) or not re.fullmatch(r'[0-9a-f]{40}',revision):return False
    parts=urlsplit(url)
    if parts.scheme!='https' or parts.netloc not in ('github.com','huggingface.co') or parts.query or parts.fragment:return False
    segments=parts.path.strip('/').split('/')
    return len(segments)>=5 and segments[2] in ('blob','resolve') and segments[3]==revision

def verify_family_provenance(metadata,provenance):
    from research.bpd_foundations.overnight3050.collect_pairs import parse
    rows=json.loads(metadata.read_text(encoding='utf8'))
    _,families,splits=parse(rows)
    spec=json.loads(provenance.read_text(encoding='utf8'))
    if spec.get('schema_version')!=1 or spec.get('metadata_sha256')!=sha_stream(metadata):
        raise ValueError('provenance metadata binding mismatch')
    entries=spec.get('families')
    if not isinstance(entries,list):raise ValueError('missing provenance families')
    by_name={};architectures=set();summary={}
    for entry in entries:
        name=entry.get('family');arch=entry.get('architecture_id');split=entry.get('split')
        if (not isinstance(name,str) or not name.strip() or name in by_name or
            not isinstance(arch,str) or not arch.strip() or arch.casefold() in architectures or
            split not in ('fit','dev','custom') or not isinstance(entry.get('auditor'),str) or not entry['auditor'].strip() or
            not _pinned_url(entry.get('source_url',''),entry.get('source_revision'))):
            raise ValueError('invalid or duplicate architecture provenance')
        source=_evidence_path(provenance.parent,entry.get('source_file',''))
        schema=_evidence_path(provenance.parent,entry.get('tensor_manifest',''))
        if sha_stream(source)!=entry.get('source_sha256') or sha_stream(schema)!=entry.get('tensor_manifest_sha256'):
            raise ValueError('architecture evidence hash mismatch')
        manifest=json.loads(schema.read_text(encoding='utf8'))
        if manifest.get('schema_version')!=1 or manifest.get('architecture_id')!=arch or not isinstance(manifest.get('tensors'),list):
            raise ValueError('invalid architecture tensor manifest')
        tensors=set()
        for tensor in manifest['tensors']:
            key,shape=tensor.get('key'),tensor.get('shape')
            if not isinstance(key,str) or not key or not isinstance(shape,list) or any(type(v) is not int or v<=0 for v in shape):
                raise ValueError('invalid tensor in architecture evidence')
            item=(key,tuple(shape))
            if item in tensors:raise ValueError('duplicate tensor in architecture evidence')
            tensors.add(item)
        selected=[r for r in rows if r['family']==name]
        if not selected or any(r['split']!=split or (r['key'],tuple(r['shape'])) not in tensors for r in selected):
            raise ValueError('architecture evidence does not cover metadata family')
        by_name[name]=entry;architectures.add(arch.casefold())
        summary[name]={'architecture_id':arch,'split':split,'source_url':entry['source_url'],
                       'source_sha256':entry['source_sha256'],'tensor_manifest_sha256':entry['tensor_manifest_sha256'],
                       'auditor':entry['auditor'],'selected_tensors':len(selected)}
    if set(by_name)!=set(families.tolist()) or len(splits)!=len(rows):raise ValueError('provenance family coverage mismatch')
    return summary
